"""Mechanical selection of the shared cloze word bank."""
from collections import deque
from random import shuffle

from app.online.assessment_catalog import (
    fitb_comparison_key, is_pure_text_fitb_value, normalize_fitb_answer_key,
)


def catalog_terms(catalog):
    """Canonical, distinct catalog terms in a persisted randomized order."""
    entries = catalog.get("fitb_bank") or []
    terms = {}
    for entry in entries:
        term = str(entry.get("answer") or "").strip()
        key = normalize_fitb_answer_key(term)
        if key and is_pure_text_fitb_value(term) and not entry.get("alias_of_fitb_entry_id"):
            # Canonical entries remain eligible even if an alias has the same key.
            terms.setdefault(key, term)
    result = list(terms.values())
    shuffle(result)
    return result


def select_bank(answers, reserve, previous=None):
    """Keep existing choices and order; replace only unavailable terms."""
    previous = previous or {}
    answers = [str(term or "").strip() for term in answers]
    display_keys = {fitb_comparison_key(term) for term in answers}
    identity_keys = {normalize_fitb_answer_key(term) for term in answers}
    if (not answers or "" in identity_keys or "" in display_keys
            or len(display_keys) != len(answers) or len(identity_keys) != len(answers)):
        return None
    distractors = []
    for term in [*previous.get("distractors", []), *reserve]:
        key = fitb_comparison_key(term)
        identity = normalize_fitb_answer_key(term)
        if key and identity and key not in display_keys and identity not in identity_keys:
            display_keys.add(key)
            identity_keys.add(identity)
            distractors.append(term)
        if len(distractors) == 2:
            break
    if len(distractors) != 2:
        return None
    terms = answers + distractors
    if previous.get("bank"):
        order = previous["bank"]
        remaining = deque(term for term in terms if term not in order)
        bank = []
        for term in order:
            if term in terms:
                bank.append(term)
            elif remaining:
                bank.append(remaining.popleft())
        bank.extend(remaining)
    else:
        bank = terms.copy()
        shuffle(bank)
    return {"bank": bank, "distractors": distractors, "reserve": reserve}


def select_for_plan(items, catalog, previous=None):
    if not items:
        return None
    reserve = previous["reserve"] if previous else catalog_terms(catalog)
    return select_bank([item.get("fitb_answer") for item in items], reserve, previous)


def synchronize_section(section):
    """Update a Python-owned section only after a complete bank can be built."""
    selection = section.get("_fitb_selection")
    items = section.get("items") or []
    if not selection or not items or any(len(item.get("answers") or []) != 1 for item in items):
        return False
    updated = select_bank([item["answers"][0] for item in items], selection["reserve"], selection)
    if not updated:
        return False
    for item in items:
        item["distractors"] = list(updated["distractors"])
    section.update(word_bank=updated["bank"], _fitb_selection=updated)
    return True
