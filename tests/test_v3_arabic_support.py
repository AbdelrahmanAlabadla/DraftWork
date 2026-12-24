import pytest

from app.offline.v3.arabic_support import comparison_key, heading_role, structural_heading
from app.offline.v3.chunker import _sentences
from app.offline.v3.three_agents import ArabicFlexiblePlan, FlexiblePlan


def test_arabic_comparison_does_not_change_display():
    title = "**أَلْـدَّرْس  ٤**"
    assert comparison_key(title) == comparison_key("الدرس 4")
    assert title == "**أَلْـدَّرْس  ٤**"
    assert comparison_key("هدى") != comparison_key("هدي")
    assert comparison_key("  Figure 1.2  ") == "figure 1.2"


@pytest.mark.parametrize("title", ["■ الشكل 4","الشكل ٤","الجدول ٢","الصورة ٣","أولاً: الشكل ٤"])
def test_arabic_caption_forms(title):
    assert heading_role(title) == "caption"


def test_educational_heading_uses_structural_and_surrounding_evidence():
    prose = {"text":"يشرح هذا الدرس مفهوم الخلية ووظيفتها مع أمثلة واضحة للطلاب.", "role":"content"}
    original = ("uncertain", 3, "الوحدة الثانية: الخلية")
    unit = dict(text=original[2], role="content", parser_heading=True)
    assert structural_heading([unit,prose],0,original) == ("reliable",1,original[2])
    assert structural_heading([unit],0,original) == original
    for title in ["١. عنوان الدرس","أولاً: عنوان الموضوع","كيف تؤثر الحرارة في سرعة التفاعل الكيميائي داخل الخلية؟","تجربة انتقال الحرارة"]:
        assert structural_heading([dict(unit,text=title),prose],0,("uncertain",None,title))[0] == "reliable"
    for title in ["فُسّر البيانات","أتعلم من هذا الدرس أن","أقارن وأستنتج","فهم الأفكار الرئيسية"]:
        assert heading_role(title) == "arabic_supplementary"
    assert heading_role("أهمية الكتابة في علم الأحياء") is None


def test_arabic_sentence_offsets_and_protected_units():
    text = "ذكر Dr. Ali أن الرقم ٣.١٤ مهم؛  ثم تابع الفقرة؟\n١. اشرح السبب.\n٢. قارن النتائج."
    unit = dict(id="a",text=text)
    parts = _sentences(unit,False,True)
    assert "".join(p["text"] for p in parts) == text
    assert any("Dr. Ali" in p["text"] and "٣.١٤" in p["text"] for p in parts)
    assert any(p["text"].startswith("١. اشرح") for p in parts)
    assert len(_sentences(unit,True,True)) == 1
    english = dict(id="e",text="Dr. Ali arrived. Then he started.")
    assert _sentences(english,False,True) == _sentences(english,False,False)


def test_optional_arabic_title_on_reparent_keeps_other_fields():
    plan = dict(node_id="child",status="reparent",reason="Different parent",destination_id="new",
                unit_ids=[],new_title="دورة كربس",destination_title=None)
    assert ArabicFlexiblePlan(**plan).new_title == "دورة كربس"
    with pytest.raises(ValueError):
        FlexiblePlan(**plan)
