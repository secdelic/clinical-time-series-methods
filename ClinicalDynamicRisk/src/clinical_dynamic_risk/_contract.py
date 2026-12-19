def _identifier(row, field):
    value = row.get(field)
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"Missing or invalid identifier: {field}")
    text = str(value)
    if text != text.strip() or text.upper() in ("", "NULL", "NA", "NAN", "NONE", "UNKNOWN"):
        raise ValueError(f"Blank or ambiguous identifier: {field}")
    return text
