"""One set of explicit customer requirements for both agent tools and offline selection."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Optional


def _operating_limits(query: str) -> tuple[Optional[float], Optional[float]]:
    """Read device operating requirements in Celsius, keeping junction and plate limits separate."""
    text = query.lower().replace("−", "-")
    if re.search(r"\b(junction|ttp|thermal transfer plate)\b", text):
        return None, None
    number = r"[+-]?\d+(?:\.\d+)?"
    unit = r"(?:°\s*|degrees?\s+)?c(?:elsius)?\b"
    # A bare signed range can also occur in a question about operating temperature.
    # Do not reinterpret voltage, power or memory requirements as degrees.
    end = unit
    if re.search(r"\b(?:operat\w*|ambient|temperatures?|temp)\b|-\d+\s*(?:°\s*c\s*)?to\s*\+", text):
        end = rf"(?:{unit}|(?=[?.,!]|$))"
    span = re.search(
        rf"(?<![\w.])({number})\s*(?:{unit})?\s*(?:to|through|and|[-–—])\s*({number})\s*{end}", text
    )
    if span:
        return float(span[1]), float(span[2])
    point = re.search(rf"(?<![\w.])({number})\s*{unit}", text)
    if not point:
        return None, None
    value = float(point[1])
    before = text[:point.start()].rstrip()
    if before.endswith(("down to", "minimum", "as low as")):
        return value, None
    if before.endswith(("up to", "maximum", "as high as")):
        return None, value
    return value, value


_WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()
_COUNT = r"(\d+|" + "|".join(_WORDS) + r")"
_DECIMAL = r"\d+(?:\.\d+)?"
_VOLTS = re.compile(
    rf"(?<![\w.])({_DECIMAL})(?:\s*(?:v(?:olts?)?)?\s*(?:to|[–—-])\s*({_DECIMAL}))?"
    r"\s*(?:v(?:olts?)?(?:\s*dc)?)\b", re.I,
)


def voltage_span(value: str) -> tuple[float, float] | None:
    match = _VOLTS.search(value)
    if not match:
        return None
    return float(match[1]), float(match[2] or match[1])


def voltage_covers(raw: str | None, low: float, high: float) -> bool:
    """An unparseable or missing DC input cannot satisfy a voltage requirement."""
    limits = voltage_span(raw or "")
    return bool(limits and limits[0] <= low <= high <= limits[1])


def _count(text: str, label: str) -> int | None:
    match = re.search(rf"\b{_COUNT}\s*(?:x|×)?\s*{label}\b", text)
    if match:
        return int(match[1]) if match[1].isdigit() else _WORDS.index(match[1])
    return None


@dataclass(frozen=True)
class Requirements:
    active_only: bool = False
    exclude_eol: bool = False
    require_poe: bool = False
    require_can: bool = False
    require_gmsl: bool = False
    require_gmsl2: bool = False
    min_gmsl_inputs: int | None = None
    min_poe_ports: int | None = None
    min_ethernet_ports: int | None = None
    min_can_ports: int | None = None
    min_memory_gb: float | None = None
    min_fp4_tflops: float | None = None
    min_int8_tops: float | None = None
    int8_mode: str | None = None
    max_operating_temp_min_c: float | None = None
    min_operating_temp_max_c: float | None = None
    input_voltage: tuple[float, float] | None = None
    certifications_contains: str | None = None
    cooling_contains: str | None = None
    cellular_contains: str | None = None
    ip_rating: str | None = None
    product_category: str | None = None
    product_name: str | None = None
    manufacturer: str | None = None
    unsupported: str | None = None

    def filters(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k != "unsupported" and v is not None and v is not False}

    @classmethod
    def parse(cls, query: str) -> Requirements:
        text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", query.lower().replace("−", "-").replace("≥", ">="))
        if re.search(r"\b(compare|versus|vs|swap|which page|where|source for)\b", text) and "at least" not in text:
            return cls()
        low, high = _operating_limits(text)
        volts = voltage_span(text)
        railway = "railway" in text
        gmsl = "gmsl" in text
        camera_count = _count(text, r"gmsl2?") or _count(text, r"cameras?")
        poe = bool(re.search(r"\bpoe\b|power.over.ethernet", text))
        can_bus = bool(re.search(r"\bcan[ -]?(?:bus|fd|ports?)\b|(?<!^)\bcan(?=[,?.]| and | with | at |$)", text)
                       or re.search(r"(?<!^)\bCAN\b", query))
        cellular = re.search(r"\b([345]g)\b", text)
        ip = re.search(r"\b(ip\d\d)\b", text)
        standard = re.search(r"\b(en\s*\d{4,}(?:-\d+)*)\b", text)
        memory = re.search(rf"\b({_DECIMAL})\s*gb\b(?!/s)", text)
        # A module capacity in its name is not a filter.
        if memory and not (re.search(r"(?:at least|minimum(?: of)?|>=)\s*$", text[:memory.start()])
                           or re.match(r"\s+(?:of )?(?:ram|memory)\b", text[memory.end():])):
            memory = None
        fp4 = re.search(rf"\b({_DECIMAL})\s*(?:fp4\s*tflops|tflops\s*fp4)\b", text)
        tops = re.search(rf"\b({_DECIMAL})\s*(?:int8\s*)?tops\b", text)
        mode = "super" if "super" in text else "base" if "base" in text else None
        category = None
        if "developer kit" in text and ("fp4" in text or "which" in text):
            category = "Developer Kit"
        elif "partner" in text or "edge system" in text:
            category = "Partner"
        unsupported = None
        if low is not None and high is not None and low > high:
            unsupported = "Please put the lower operating temperature first."
        if volts and volts[0] > volts[1]:
            unsupported = "Please put the lower DC input voltage first."
        if re.search(r"(?:\d\s*v\s*ac\b|\bac input|\bvolts? ac)", text):
            unsupported = "The catalog does not establish AC input compatibility."
        if re.search(r"\b(?:at least|minimum|>=)\s+[\w.]+\s*(?:usb|mipi|serial|hdmi|m\.2|pcie)\b", text):
            unsupported = "I cannot verify that interface count in this filter. Please check the product evidence."
        if re.search(r"\b(?:without|no)\s+(?:poe|can|5g|gmsl2?|fanless)\b", text):
            unsupported = "Please verify the excluded feature in the datasheet. Absence cannot be inferred from a blank field."
        if len(_VOLTS.findall(text)) > 1:
            unsupported = "Please specify one DC supply or a single continuous input range."
        if re.search(r"\d\s*(?:°\s*)?f(?:ahrenheit)?\b", text):
            unsupported = "Please specify the device operating limits in Celsius."
        if re.search(r"(?:\bat most|\bfewer than|\bless than|\bno more than|<=|≤)\s*[\w.]+\s*(?:gb|fp4|tflops|tops|poe|gmsl)", text):
            unsupported = "That upper-bound filter is unavailable. I can check minimum capacities and counts."
        return cls(
            active_only=bool(re.search(r"\bactive\b", text)) or railway,
            exclude_eol=bool(re.search(r"(?:exclude|skip|non[- ]?)\s*eol", text)),
            require_poe=poe, require_can=can_bus, require_gmsl=gmsl,
            require_gmsl2="gmsl2" in text,
            min_gmsl_inputs=camera_count,
            min_poe_ports=_count(text, "poe"),
            min_ethernet_ports=_count(text, r"(?:ethernet|gbe|lan)"),
            min_can_ports=_count(text, "can"),
            min_memory_gb=float(memory[1]) if memory else None,
            min_fp4_tflops=float(fp4[1]) if fp4 else None,
            min_int8_tops=float(tops[1]) if tops else None, int8_mode=mode if tops else None,
            max_operating_temp_min_c=low, min_operating_temp_max_c=high,
            input_voltage=volts,
            certifications_contains=standard[1].upper().replace(" ", "") if standard else "EN50155" if railway else None,
            cooling_contains="fanless" if "fanless" in text else None,
            cellular_contains=cellular[1].upper() if cellular else None,
            ip_rating=ip[1].upper() if ip else None,
            product_category=category,
            manufacturer="NVIDIA" if re.search(r"\bnvidia\b", text) else None,
            unsupported=unsupported,
        )
