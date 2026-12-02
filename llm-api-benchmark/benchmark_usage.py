"""Provider-reported token counts; missing usage is never estimated from text."""
import statistics

TOKEN_FIELDS = ("input_tokens", "output_tokens", "total_tokens")


def token_counts(response):
    usage = getattr(response, "usage_metadata", None) or {}
    metadata = getattr(response, "response_metadata", None) or {}
    fallback = metadata.get("token_usage") or metadata.get("usage") or {}
    aliases = {"input_tokens": "prompt_tokens", "output_tokens": "completion_tokens",
               "total_tokens": "total_tokens"}
    counts = {}
    for field in TOKEN_FIELDS:
        value = usage.get(field, fallback.get(field, fallback.get(aliases[field])))
        counts[field] = value if type(value) is int and value >= 0 else None
    if counts["total_tokens"] is None and all(
            counts[field] is not None for field in TOKEN_FIELDS[:2]):
        counts["total_tokens"] = counts["input_tokens"] + counts["output_tokens"]
    return counts


def sum_tokens(calls):
    """Only report a total when every API call supplied that count."""
    return {field: sum(call[field] for call in calls)
            if calls and all(call.get(field) is not None for call in calls) else None
            for field in TOKEN_FIELDS}


def token_summary(rows):
    report = {}
    for field in TOKEN_FIELDS:
        values = [row[field] for row in rows if row.get(field) is not None]
        report[field] = {"n": len(values)}
        if values:
            report[field].update(
                mean_tokens=statistics.mean(values), median_tokens=statistics.median(values),
                stdev_tokens=statistics.stdev(values) if len(values) > 1 else None,
                min_tokens=min(values), max_tokens=max(values), values_tokens=values)
    return report
