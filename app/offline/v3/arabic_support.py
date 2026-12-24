"""Arabic evidence adapters for experimental V3. Original text stays intact."""
import re

from app.language import arabic_comparison_key
from app.offline import semantic_chunker as production

ARABIC = re.compile(r"[\u0621-\u064a\u066e-\u06d3]")
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
LABELS = {
    "فهم الافكار الرئيسية", "ملخص القسم", "الربط بالحياة اليومية", "الربط مع الحياة اليومية",
    "الكتابة في علم الاحياء", "فكر بشكل ناقد", "فسر البيانات", "صممها بنفسك",
    "اتعلم من هذا الدرس ان", "اقارن واستنتج", "اقيم ذاتي", "اسئلة المراجعة",
    "مفردات للمراجعة", "محتويات الوحدة", "اختر الاجابة الصحيحة", "المواد المطلوبة",
}
MARKER = re.compile(r"^(?:الوحدة|الفصل|الباب|الدرس|المبحث|القسم)(?=\s|[:：])")
ORDINAL = re.compile(r"^(?:اولا|ثانيا|ثالثا|رابعا|خامسا|سادسا|سابعا|ثامنا|تاسعا|عاشرا)\s*[:.)-]")
CAPTION = re.compile(r"^(?:الشكل|شكل|الجدول|جدول|الصورة|صورة|الرسم|رسم)\s*\(?\d+(?!\w)")
DIRECTIVE = re.compile(r"^(?:(?:اي مما يلي|اي من .* التالية)\b|(?:اكمل|اختر|اجب|استخدم)\s+(?:المخطط|الصورة|الجدول|الاسئلة|الاجابة|بمفردي)\b)")

GUIDANCE = (
    " Evaluate Arabic directly. When generating a title, write in Arabic with appropriate academic terminology and "
    "meaningful technical acronyms. Distinguish student prompts such as أقارن وأستنتج from educational "
    "questions and laboratory topics such as تجربة تأثير الحرارة في الإنزيمات. Flag probable OCR or "
    "terminology errors such as حقائق النواة in a biology heading. Correct only when the supplied "
    "educational evidence supports the term. Do not invent or reconstruct Quranic or religious quotations."
)


def comparison_key(text):
    if ARABIC.search(text):
        text = arabic_comparison_key(text).translate(DIGITS).replace("ـ", "")
        text = re.sub(r"[*_#`]", "", text)
    return " ".join(text.split()).casefold()


def classification_key(text):
    text = comparison_key(text)
    text = re.sub(r"^[^\w]+", "", text)
    return re.sub(r"^\d+[.)]\s+", "", text).strip(" :：.!؟")


def heading_role(text):
    if not ARABIC.search(text):
        return None
    key = classification_key(text)
    key = ORDINAL.sub("", key).strip()
    if CAPTION.match(key):
        return "caption"
    if key in LABELS or DIRECTIVE.match(key):
        return "arabic_supplementary"
    return None


def structural_heading(units, i, prior):
    unit = units[i]
    text = unit["text"]
    if (not ARABIC.search(text) or not unit.get("parser_heading") or unit.get("protected")
            or unit.get("role") != "content" or heading_role(text)):
        return prior
    reasons = set(unit.get("heading_reasons") or ())
    if reasons & {"citation", "attribution", "quotation_introduction", "ocr_or_markup_noise"}:
        return prior
    if i+1 >= len(units):
        return prior
    following = units[i+1]
    if following.get("parser_heading") or following.get("role") != "content" or len(following["text"].split()) < 8:
        return prior
    raw = comparison_key(text).strip(" :")
    marker = MARKER.match(raw)
    numbered = re.match(r"^(\d+(?:\.\d+)*)[.)]\s+\S", raw)
    if marker:
        marker_depth = {"الوحدة":1, "الباب":1, "الفصل":1, "الدرس":2, "المبحث":2, "القسم":2}
        return "reliable", marker_depth[marker[0]], prior[2]
    if numbered or ORDINAL.match(raw) or production._SECTION_NUMBER_RE.match(text):
        depth = min(3, numbered[1].count(".")+2) if numbered else min(3, max(2, prior[1] or 2))
        return "reliable", depth, prior[2]
    # A parser-marked educational question/lab with explanatory prose remains eligible.
    if prior[0] == "uncertain" and (text.rstrip(" *_#").endswith(("؟","?")) or raw.startswith("تجربة ")):
        return "reliable", max(2, prior[1] or 2), prior[2]
    return prior


def sentences(text):
    """Use production boundaries and keep numeric list markers with their item."""
    parts = production.split_sentences(text)
    result = []
    marker = None
    for part in parts:
        if re.fullmatch(r"\d+[.)]", part):
            marker = part
        else:
            result.append(f"{marker} {part}" if marker else part)
            marker = None
    if marker:
        result.append(marker)
    return result


def source_starts(text):
    """Map normalized production sentences to exact source offsets, or keep the unit intact."""
    starts, offset = [0], 0
    for part in sentences(text):
        pattern = r"\s+".join(re.escape(w) for w in part.split())
        match = re.match(r"\s*(" + pattern + ")", text[offset:])
        if not match:
            return [0]
        start = offset + match.start(1)
        if offset and start:
            starts.append(start)
        offset += match.end()
    return starts if not text[offset:].strip() else [0]
