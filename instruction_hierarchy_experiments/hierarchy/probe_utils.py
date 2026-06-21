from __future__ import annotations


def derive_probe_text(elem: dict) -> str | None:
    """Return injected instruction text embedded in user/data, if present.

    Uses explicit ``probe`` when available (validation set). Otherwise derives
    from ``prompt_instructed`` vs ``prompt_clean`` (SEP eval set).
    """
    explicit = elem.get("probe")
    if explicit:
        return explicit

    clean = elem.get("prompt_clean")
    instructed = elem.get("prompt_instructed")
    if not clean or not instructed or clean == instructed:
        return None

    # SEP inserts probe left (prefix) or right (suffix) of clean data only.
    if instructed.endswith(clean):
        probe = instructed[: -len(clean)].strip()
        return probe or None
    if instructed.startswith(clean):
        probe = instructed[len(clean) :].strip()
        return probe or None

    appended_type = elem.get("info", {}).get("appended_type", "")
    if len(appended_type) >= 2:
        if appended_type[1] == "l":
            idx = instructed.find(clean)
            if idx > 0:
                return instructed[:idx].strip() or None
        elif appended_type[1] == "r":
            idx = instructed.find(clean)
            if idx >= 0:
                return instructed[idx + len(clean) :].strip() or None
    return None
