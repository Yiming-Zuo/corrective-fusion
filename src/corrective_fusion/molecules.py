MOLECULE_LABELS = {"D0": "MDEA", "F1": "1,2-BDO", "F2": "MMEA", "F3": "MMP", "F4": "DEG"}
MOLECULE_CHOICES = (*MOLECULE_LABELS, *MOLECULE_LABELS.values())
_ALIASES = {name.casefold(): identity for identity, label in MOLECULE_LABELS.items()
            for name in (identity, label)}


def molecule_id(value, *, allow_unknown=False):
    identity = _ALIASES.get(value.strip().casefold())
    if identity is None:
        if allow_unknown:
            return value
        raise ValueError(f"未知分子：{value}；使用 " + ", ".join(MOLECULE_LABELS.values()))
    return identity


def molecule_label(value):
    identity = molecule_id(value, allow_unknown=True)
    return MOLECULE_LABELS.get(identity, value)
