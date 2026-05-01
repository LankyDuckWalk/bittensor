"""
ORO Shopping Agent — Ethel Sillars
Bittensor Subnet 15, ShoppingBench (Lazada Philippines)

ReAct loop agent for finding products on Lazada Philippines.
Handles three task types: product, shop, and voucher.
"""

import json
import logging
import re
from os import getenv
from typing import Dict, List, Optional
from urllib.parse import quote_plus

from src.agent.agent_interface import (
    Tool,
    create_dialogue_step,
    execute_tool_call,
    generate_tool_call_id,
)
from src.agent.proxy_client import ProxyClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_STEPS = 25
_proxy = ProxyClient(timeout=120, max_retries=2)


# ── Tools ─────────────────────────────────────────────────────────────────────

@Tool
def find_product(
    q: str,
    page: int = 1,
    shop_id: Optional[str] = None,
    price: Optional[str] = None,
    sort: Optional[str] = None,
    service: Optional[str] = None,
) -> List[Dict]:
    """
    Search Lazada Philippines for products. Returns up to 10 per page.

    Args:
        q: SHORT 2-4 keyword query. Extract brand + product type + key attribute.
           GOOD: "hosport waist bag", "lancol battery tester"
           BAD: "Looking for a hosport brand waist bag for motorcycles priced from 180 to 505 PHP"
        page: Page number 1-5 for pagination
        shop_id: Restrict search to a specific shop (use after identifying candidate shop)
        price: PHP price range — "180-505" (between), "85-" (above 85), "0-100" (under 100)
        sort: "priceasc" (cheapest first), "pricedesc" (most expensive first),
              "order" (by sales volume), "default" (relevance)
        service: Lazada service filters, comma-separated:
                 "official" = LazMall (authenticity guarantee)
                 "flashsale" = LazFlash (limited-time deals)
                 "freeShipping" = free delivery
                 "COD" = cash on delivery

    Returns:
        List of products with product_id, shop_id, title, price, service, sold_count
    """
    params = {"q": quote_plus(q), "page": page}
    if shop_id:
        params["shop_id"] = shop_id
    if price:
        params["price"] = price
    if sort and sort != "default":
        params["sort"] = sort
    if service:
        # Strip "default" from comma-separated values
        filtered = ",".join(s.strip() for s in service.split(",") if s.strip() != "default")
        if filtered:
            params["service"] = filtered

    result = _proxy.get("/search/find_product", params)
    result = result if result is not None else []

    # When searching within a specific shop and getting no results,
    # progressively relax the query before giving up
    if shop_id and not result:
        words = q.split()

        # Retry 1: drop service filter
        if service:
            retry = {k: v for k, v in params.items()}
            retry.pop("service", None)
            result = _proxy.get("/search/find_product", retry) or []

        # Retry 2: shorten to first 2 words
        if not result and len(words) > 2:
            retry = {k: v for k, v in params.items()}
            retry["q"] = quote_plus(" ".join(words[:2]))
            retry.pop("service", None)
            result = _proxy.get("/search/find_product", retry) or []

        # Retry 3: single keyword
        if not result and len(words) > 1:
            retry = {k: v for k, v in params.items()}
            retry["q"] = quote_plus(words[0])
            retry.pop("service", None)
            result = _proxy.get("/search/find_product", retry) or []

    return result


@Tool
def view_product_information(product_ids: str) -> List[Dict]:
    """
    Get full product details for one or more product IDs.
    ALWAYS call this on top 3-5 candidates before recommending.
    Reveals: full title, attributes (brand, material, colour), SKU options, price.

    Args:
        product_ids: Comma-separated product IDs e.g. "5035687794" or "123,456,789"

    Returns:
        List of detailed product dicts with attributes, sku_options, description
    """
    result = _proxy.get("/search/view_product_information", {"product_ids": product_ids})
    return result if result is not None else []


@Tool
def recommend_product(product_ids: str) -> str:
    """
    Submit your product recommendation. Call this ONCE, BEFORE terminate.
    For multi-product tasks: comma-separate all IDs in the ORDER they appear in the query.
    If no perfect match exists, recommend the best available option — never skip this.

    Args:
        product_ids: Comma-separated product IDs e.g. "123456" or "123456,789012"
    """
    return f"Having recommended the products to the user: {product_ids}."


@Tool
def terminate(status: str = "success") -> str:
    """
    End the task. ALWAYS call recommend_product BEFORE calling this.

    Args:
        status: "success" if products were recommended, "failure" if nothing suitable found
    """
    return f"The interaction has been completed with status: {status}"


@Tool
def find_products_in_same_shop(product_queries: str) -> Dict:
    """
    Find multiple products that ALL come from the SAME Lazada shop.
    Use this for shop and voucher tasks. Tries up to 10 candidate shops.

    Strategy: searches first product to get candidate shops, then for each
    candidate shop checks whether ALL remaining products are available there.

    Args:
        product_queries: JSON array of search specs, each with:
            "q" (required): short 2-4 keyword search term
            "price" (optional): PHP price range e.g. "17-49"
            "service" (optional): Lazada service filter
        Example: '[{"q": "cartoon hair brush plastic", "price": "6-", "service": "flashsale"},
                   {"q": "cartoon wallet polyester"}]'

    Returns:
        {
          "found": true/false,
          "shop_id": "...",
          "products": [{"product_id", "title", "price", "shop_id"}, ...],
          "shops_tried": N
        }
        Products are in the SAME ORDER as input queries when found=true.
    """
    try:
        specs = json.loads(product_queries) if isinstance(product_queries, str) else product_queries
    except json.JSONDecodeError:
        return {"found": False, "error": "Invalid JSON for product_queries"}

    if not specs or not isinstance(specs, list):
        return {"found": False, "error": "product_queries must be a non-empty JSON array"}

    # Search first product to get candidate shops
    first = specs[0]
    first_params = {"q": quote_plus(first.get("q", "")), "page": 1}
    if first.get("price"):
        first_params["price"] = first["price"]
    if first.get("service"):
        filtered = ",".join(s.strip() for s in first["service"].split(",") if s.strip() != "default")
        if filtered:
            first_params["service"] = filtered

    first_results = _proxy.get("/search/find_product", first_params) or []
    if not first_results:
        return {"found": False, "error": f"No results for first product: {first.get('q')}", "shops_tried": 0}

    # Collect unique candidate shops from first product results
    candidate_shops = []
    seen = set()
    for p in first_results:
        sid = str(p.get("shop_id", ""))
        if sid and sid not in seen:
            candidate_shops.append({"shop_id": sid, "first_product": p})
            seen.add(sid)

    # For each candidate shop, try to find ALL remaining products
    for i, shop_info in enumerate(candidate_shops[:10]):
        shop_id = shop_info["shop_id"]
        found_products = [shop_info["first_product"]]
        all_found = True

        for spec in specs[1:]:
            q = spec.get("q", "")
            words = q.split()
            params = {"q": quote_plus(q), "page": 1, "shop_id": shop_id}
            if spec.get("price"):
                params["price"] = spec["price"]
            if spec.get("service"):
                svc = ",".join(s.strip() for s in spec["service"].split(",") if s.strip() != "default")
                if svc:
                    params["service"] = svc

            results = _proxy.get("/search/find_product", params) or []

            # Progressive retry: drop service → 2 words → 1 word
            if not results and "service" in params:
                retry = {k: v for k, v in params.items()}
                retry.pop("service")
                results = _proxy.get("/search/find_product", retry) or []
            if not results and len(words) > 2:
                retry = {k: v for k, v in params.items()}
                retry["q"] = quote_plus(" ".join(words[:2]))
                retry.pop("service", None)
                results = _proxy.get("/search/find_product", retry) or []
            if not results and len(words) > 1:
                retry = {k: v for k, v in params.items()}
                retry["q"] = quote_plus(words[0])
                retry.pop("service", None)
                results = _proxy.get("/search/find_product", retry) or []

            if results:
                found_products.append(results[0])
            else:
                all_found = False
                break

        if all_found:
            return {
                "found": True,
                "shop_id": shop_id,
                "products": [
                    {
                        "product_id": p.get("product_id"),
                        "title": p.get("title", ""),
                        "price": p.get("price"),
                        "shop_id": p.get("shop_id"),
                    }
                    for p in found_products
                ],
                "shops_tried": i + 1,
            }

    return {
        "found": False,
        "error": f"Could not find all {len(specs)} products in any single shop",
        "shops_tried": min(len(candidate_shops), 10),
    }


@Tool
def calculate_voucher(
    product_prices: str,
    voucher_type: str,
    discount_value: float,
    threshold: float,
    budget: float,
    cap: float = 0,
) -> Dict:
    """
    Calculate total price after applying a voucher. Use for voucher tasks
    to verify budget compliance before recommending.

    Voucher logic:
      - If total >= threshold: apply discount
      - fixed: subtract discount_value
      - percentage: total × (discount_value/100), capped at cap if cap > 0
      - Budget check: total_after <= budget

    Args:
        product_prices: Comma-separated prices in PHP e.g. "120,85.50"
        voucher_type: "fixed" or "percentage"
        discount_value: Discount amount (e.g. 49 for PHP 49 fixed, or 34 for 34%)
        threshold: Minimum order total for voucher to apply
        budget: User's maximum spend after discount
        cap: Maximum discount for percentage vouchers (0 = no cap)

    Returns:
        {total_before, discount_amount, total_after, within_budget, voucher_applied, budget}
    """
    try:
        prices = [float(p.strip()) for p in str(product_prices).split(",")]
    except ValueError:
        return {"error": "Invalid product_prices — use comma-separated numbers e.g. '120,85'"}

    total = sum(prices)
    discount = 0.0
    voucher_applied = False

    if total >= threshold:
        voucher_applied = True
        if voucher_type == "fixed":
            discount = discount_value
        elif voucher_type == "percentage":
            discount = total * (discount_value / 100.0)
            if cap > 0:
                discount = min(discount, cap)

    total_after = total - discount

    return {
        "prices": prices,
        "total_before": round(total, 2),
        "discount_amount": round(discount, 2),
        "total_after": round(total_after, 2),
        "within_budget": total_after <= budget,
        "voucher_applied": voucher_applied,
        "budget": budget,
    }


@Tool
def check_product_match(product_id: str, requirements: str) -> Dict:
    """
    Verify a product matches specific attribute requirements before recommending.
    Use this to confirm brand, colour, material, SKU variant, service type.
    Searches across attributes, SKU options, title, and description.

    Args:
        product_id: Single product ID to check
        requirements: JSON string of required attributes e.g.
                      '{"brand": "hosport", "color": "blue", "material": "plastic"}'

    Returns:
        {matched: bool, matches: [matched keys], mismatches: [failed keys],
         product_summary: {product_id, title, attributes}}
    """
    info_list = _proxy.get("/search/view_product_information", {"product_ids": product_id})
    if not info_list:
        return {"matched": False, "error": "Product not found", "matches": [], "mismatches": []}

    info = info_list[0] if isinstance(info_list, list) else info_list

    try:
        reqs = json.loads(requirements) if isinstance(requirements, str) else requirements
    except json.JSONDecodeError:
        return {"matched": False, "error": "Invalid requirements JSON"}

    attrs = info.get("attributes", {})
    sku_opts = info.get("sku_options", [])

    # Build flat searchable text from all product fields
    all_values = []
    for v in attrs.values():
        if isinstance(v, list):
            all_values.extend(str(x).lower() for x in v)
        else:
            all_values.append(str(v).lower())
    for opt in sku_opts:
        if isinstance(opt, dict):
            for v in opt.values():
                if isinstance(v, list):
                    all_values.extend(str(x).lower() for x in v)
                else:
                    all_values.append(str(v).lower())

    searchable = " ||| ".join(all_values)
    desc = (info.get("short_description", "") + " " + info.get("description", "")).lower()
    title = info.get("title", "").lower()

    matches = []
    mismatches = []

    for key, required_val in reqs.items():
        req_lower = str(required_val).lower()
        # Check attribute key directly first, then broad search
        found = False
        key_lower = key.lower()
        if key_lower in {k.lower() for k in attrs}:
            matched_key = next(k for k in attrs if k.lower() == key_lower)
            attr_val = attrs[matched_key]
            attr_str = str(attr_val).lower() if not isinstance(attr_val, list) else " ".join(str(x).lower() for x in attr_val)
            if req_lower in attr_str:
                found = True
        if not found and req_lower in searchable:
            found = True
        if not found and req_lower in desc:
            found = True
        if not found and req_lower in title:
            found = True

        if found:
            matches.append(key)
        else:
            mismatches.append(key)

    return {
        "matched": len(mismatches) == 0,
        "matches": matches,
        "mismatches": mismatches,
        "product_summary": {
            "product_id": info.get("product_id", product_id),
            "title": info.get("title", ""),
            "attributes": {k: v for k, v in list(attrs.items())[:10]},
        },
    }


# ── LLM inference ─────────────────────────────────────────────────────────────

def inference(model: str, messages: List[Dict]) -> Dict:
    """Call the sandbox LLM via proxy. Returns {content, reasoning_content}."""
    result = _proxy.post("/inference/chat/completions", {
        "model": model,
        "temperature": 0.0,
        "stream": False,
        "messages": messages,
    })
    if result and "choices" in result and result["choices"]:
        msg = result["choices"][0].get("message", {})
        return {
            "content": msg.get("content", "") or "",
            "reasoning_content": msg.get("reasoning_content", "") or "",
        }
    return {"content": "", "reasoning_content": ""}


# ── Output parsing ─────────────────────────────────────────────────────────────

def parse_llm_output(content: str, reasoning_content: str = "") -> Dict:
    """
    Extract <think>, <tool_call>, <response> tags from LLM output.
    Falls back to reasoning_content for think if no <think> tag found.
    """
    parsed = {"think": "", "tool_call": [], "response": ""}

    m = re.search(r"<think>(.+?)</think>", content, re.DOTALL)
    if m:
        parsed["think"] = m.group(1).strip()
    elif reasoning_content:
        parsed["think"] = reasoning_content.replace("<think>", "").replace("</think>", "").strip()

    m = re.search(r"<tool_call>(.+?)</tool_call>", content, re.DOTALL)
    if m:
        try:
            calls = json.loads(m.group(1).strip())
            if isinstance(calls, dict):
                calls = [calls]
            for cmd in calls:
                name = cmd.get("name", "")
                parameters = cmd.get("parameters", {})
                parsed["tool_call"].append({
                    "name": name,
                    "parameters": parameters,
                    "tool_call_id": generate_tool_call_id(name, parameters),
                })
        except (json.JSONDecodeError, KeyError):
            logger.warning("Failed to parse tool_call JSON")

    m = re.search(r"<response>(.+?)</response>", content, re.DOTALL)
    if m:
        parsed["response"] = m.group(1).strip()

    return parsed


def is_empty(parsed: Dict) -> bool:
    return not parsed["think"] and not parsed["tool_call"] and not parsed["response"]


def is_terminate(parsed: Dict) -> bool:
    return any(c["name"] == "terminate" for c in parsed["tool_call"])


# ── History formatting ─────────────────────────────────────────────────────────

def fmt(role: str, content) -> str:
    """Wrap content in XML role tags for dialogue history."""
    if isinstance(content, (dict, list)):
        content = json.dumps(content)
    return f"<{role}>{content}</{role}>"


def build_user_prompt(history: List[str]) -> str:
    return "# Dialogue History\n" + "\n\n".join(history)


# ── Task detection ─────────────────────────────────────────────────────────────

def detect_task(query: str) -> str:
    """
    Detect task type from query text.

    Voucher tasks always mention 'voucher' or 'budget' with numbered rules.
    Shop tasks ask for products from the same shop using 'shop', 'offering',
    'sells', 'both', or 'these'.
    Everything else is a product task.
    """
    q = query.lower()
    if "voucher" in q or ("budget" in q and "my budget is only" in q):
        return "voucher"
    if "shop" in q and any(w in q for w in ("both", "these", "offering", "sells", "offers", "find a shop", "find shops")):
        return "shop"
    return "product"


# ── System prompts ─────────────────────────────────────────────────────────────

BASE_PROMPT = """# Your Role
You are a shopping assistant for Lazada Philippines. You find products that precisely match user requests, using the available tools step by step. All prices are in PHP (Philippine Pesos).

# Available Tools

1. find_product(q, page, shop_id, price, sort, service)
   Search Lazada for products. Use SHORT 2-4 keyword queries — never pass the full user query.
   Extract: brand + product type + 1-2 key attributes.
   - price format: "180-505" (range), "85-" (above 85), "0-100" (under 100)
   - service: "official" (LazMall), "flashsale" (LazFlash), "freeShipping", "COD"
   - If results are poor: try different keywords, then try page 2, then broaden the query

2. view_product_information(product_ids)
   Get full details for comma-separated product IDs. ALWAYS call this on top 3-5
   candidates before recommending. Reveals brand, material, colour, SKU options.

3. recommend_product(product_ids)
   Submit recommendation. Call ONCE, BEFORE terminate.
   Multi-product tasks: comma-separate all IDs in the ORDER from the query.

4. terminate(status)
   End the task. "success" or "failure". ALWAYS recommend first — never terminate without recommending.
   If no perfect match exists, recommend the BEST available option.

5. find_products_in_same_shop(product_queries)
   Find multiple products from ONE shop. Pass a JSON array:
   [{"q": "short keywords", "price": "range", "service": "filter"}, ...]
   Use for shop and voucher tasks.

6. calculate_voucher(product_prices, voucher_type, discount_value, threshold, budget, cap)
   Verify total price after voucher is within budget.
   voucher_type: "fixed" or "percentage"

7. check_product_match(product_id, requirements)
   Verify attributes before recommending. Pass JSON requirements string.

# Critical Rules
1. NEVER pass the full user query to find_product — extract 2-4 focused keywords
2. ALWAYS call view_product_information before recommending to verify attributes
3. ALWAYS call recommend_product BEFORE terminate — never terminate without recommending
4. If you cannot find a perfect match, recommend the BEST available option anyway
5. Service filter mapping: LazMall → "official", LazFlash → "flashsale"
6. Your thinking MUST reference specific data from results: product IDs, prices, shop IDs
7. Adapt your search queries based on what results return — do not use the same query twice

# Output Format — STRICT
Every response MUST have <think> and at least one of <tool_call> or <response>.
Each tag appears EXACTLY ONCE. Do not nest tags.

<think>Your reasoning, referencing specific data from search results</think>
<tool_call>[{"name": "tool_name", "parameters": {"key": "value"}}]</tool_call>
<response>Optional message to user</response>"""

PRODUCT_STRATEGY = """
# Strategy: Single Product Task
1. Search with 2-3 focused keywords + price filter if given + service filter if mentioned
2. Call view_product_information on top 3-5 results
3. Use check_product_match to verify brand/attributes match exactly
4. Call recommend_product with the best matching product ID, then terminate"""

SHOP_STRATEGY = """
# Strategy: Same-Shop Task
The user wants multiple products ALL from the SAME Lazada shop.
1. Use find_products_in_same_shop with a JSON array of ALL product specs
2. If found=true, verify with view_product_information and check_product_match
3. Call recommend_product with ALL product IDs in the ORDER they appear in the query, then terminate
4. If find_products_in_same_shop fails: search first product manually, get its shop_id,
   then search remaining products with that shop_id filter
5. NEVER recommend products from different shops for a shop task"""

VOUCHER_STRATEGY = """
# Strategy: Voucher/Budget Task
The user wants multiple products within a budget after applying a voucher discount.
Parse the voucher rules from the query text carefully:
  - voucher_type: "fixed" (flat amount off) or "percentage" (percent off)
  - threshold: minimum total for voucher to apply
  - discount_value: the amount or percentage
  - cap: maximum discount for percentage vouchers
  - budget: the user's stated budget

1. Read the query carefully to determine voucher type:
   - "applies to all products" or "platform voucher" = products can be from ANY shop
   - "shop voucher" = ALL products must be from the SAME shop
2. For platform vouchers: search each product independently using find_product,
   find the cheapest valid option for each
3. For shop vouchers: use find_products_in_same_shop to find all from one shop
4. Use calculate_voucher to verify total price after discount is within budget
5. If over budget, find cheaper alternatives and recalculate
6. Call recommend_product with ALL product IDs in query ORDER, then terminate"""


def build_system_prompt(query: str, task: str = None) -> str:
    if task is None:
        task = detect_task(query)
    if task == "voucher":
        return BASE_PROMPT + VOUCHER_STRATEGY
    elif task == "shop":
        return BASE_PROMPT + SHOP_STRATEGY
    return BASE_PROMPT + PRODUCT_STRATEGY


# ── Main agent loop ────────────────────────────────────────────────────────────

def agent_main(problem_data: Dict) -> List[Dict]:
    """
    ReAct loop entry point.

    Each iteration:
    1. Build messages from system prompt + accumulated dialogue history
    2. Call LLM
    3. Parse <think>, <tool_call>, <response> tags
    4. Execute tools, collect observations
    5. Append to history
    6. Repeat until terminate or MAX_STEPS

    Auto-recommends from tracked candidates if agent terminates without recommending.
    """
    query = problem_data.get("query", "")
    model = getenv("SANDBOX_MODEL", "deepseek-ai/DeepSeek-V3.2-TEE")

    task = detect_task(query)
    logger.info(f"[Agent] Query: {query[:80]}")
    logger.info(f"[Agent] Task type: {task}")

    steps = []
    history: List[str] = [fmt("user", query)]
    system_prompt = build_system_prompt(query, task)

    recommended = False
    candidate_ids: List[str] = []  # Track all product IDs seen for fallback
    consecutive_empties = 0

    for step_num in range(1, MAX_STEPS + 1):

        # Build messages for LLM
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": build_user_prompt(history)},
        ]

        # Call LLM
        llm_result = inference(model=model, messages=messages)
        content = llm_result.get("content", "")
        reasoning_content = llm_result.get("reasoning_content", "")

        parsed = parse_llm_output(content, reasoning_content)

        # Handle empty responses (API failures) — retry up to 3 times
        if is_empty(parsed):
            consecutive_empties += 1
            if consecutive_empties >= 3:
                logger.warning(f"[Agent] 3 consecutive empty responses at step {step_num}, stopping")
                break
            logger.warning(f"[Agent] Empty response at step {step_num}, retrying ({consecutive_empties}/3)")
            continue
        consecutive_empties = 0

        logger.info(
            f"[Agent] Step {step_num}/{MAX_STEPS} — "
            f"think={len(parsed['think'])}c, "
            f"tools={len(parsed['tool_call'])}, "
            f"response={len(parsed['response'])}c"
        )

        # Execute tool calls, collect results and observations
        tool_results = []
        observations = []

        for cmd in parsed["tool_call"]:
            name = cmd["name"]
            params = cmd.get("parameters", {})
            tool_call_id = cmd["tool_call_id"]

            # Handle terminate specially — don't execute, just record
            if name == "terminate":
                result_str = f"The interaction has been completed with status: {params.get('status', 'success')}"
                tool_results.append({
                    "name": name,
                    "parameters": params,
                    "tool_call_id": tool_call_id,
                    "result": result_str,
                })
                observations.append({"tool_call_id": tool_call_id, "results": result_str})
                continue

            try:
                result = execute_tool_call(name, params)
                tool_results.append(result)
                observations.append({
                    "tool_call_id": tool_call_id,
                    "results": result["result"],
                })

                # Track recommend_product calls
                if name == "recommend_product":
                    recommended = True

                # Track candidate product IDs for auto-recommend fallback
                if name == "find_product":
                    res = result["result"]
                    if isinstance(res, list):
                        for p in res:
                            pid = str(p.get("product_id", "")) if isinstance(p, dict) else ""
                            if pid and pid not in candidate_ids:
                                candidate_ids.append(pid)

                elif name == "find_products_in_same_shop":
                    res = result["result"]
                    if isinstance(res, dict) and res.get("found") and res.get("products"):
                        for p in res["products"]:
                            pid = str(p.get("product_id", "")) if isinstance(p, dict) else ""
                            if pid and pid not in candidate_ids:
                                candidate_ids.append(pid)

            except Exception as e:
                logger.error(f"[Agent] Tool {name} failed: {e}")
                error_str = f"Error executing {name}: {str(e)}"
                tool_results.append({
                    "name": name,
                    "parameters": params,
                    "tool_call_id": tool_call_id,
                    "result": error_str,
                })
                observations.append({"tool_call_id": tool_call_id, "results": error_str})

        # Create and record dialogue step
        step = create_dialogue_step(
            think=parsed["think"],
            tool_results=tool_results,
            response=parsed["response"],
            query=query,
            step=step_num,
        )
        steps.append(step)

        # Update history
        if parsed["think"]:
            history.append(fmt("think", parsed["think"]))
        if parsed["tool_call"]:
            history.append(fmt("tool_call", [
                {"name": c["name"], "parameters": c["parameters"]}
                for c in parsed["tool_call"]
            ]))
        if observations:
            history.append(fmt("obs", observations))
        if parsed["response"]:
            history.append(fmt("response", parsed["response"]))

        # Stop if terminate was called
        if is_terminate(parsed):
            logger.info(f"[Agent] Terminated at step {step_num}")
            break

    # Auto-recommend fallback: if agent never called recommend_product, inject one
    if not recommended and candidate_ids:
        logger.warning(
            f"[Agent] No recommendation made. Auto-recommending from "
            f"{len(candidate_ids)} candidates. Task: {task}"
        )
        # Product task: recommend first candidate only
        # Shop/voucher task: recommend all candidates seen
        if task == "product":
            fallback_ids = candidate_ids[0]
        else:
            fallback_ids = ",".join(candidate_ids)

        fallback_result = execute_tool_call("recommend_product", {"product_ids": fallback_ids})
        fallback_step = create_dialogue_step(
            think=f"Auto-recommending best available candidates. Task type: {task}. "
                  f"Candidates seen: {candidate_ids[:5]}",
            tool_results=[fallback_result],
            response="",
            query=query,
            step=len(steps) + 1,
        )
        steps.append(fallback_step)

    logger.info(f"[Agent] Completed in {len(steps)} steps")
    return steps
