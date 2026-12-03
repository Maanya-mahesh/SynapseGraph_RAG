#(src/ingestion/pdf_parser.py)
import pytest
from src.ingestion.pdf_parser import LayoutAwarePDFParser, SectionNode
def test_section_node_structure():
    node = SectionNode(
        title="1. Introduction",
        level=1,
        content=["Paragraph 1 text.", "Paragraph 2 text."]
    )
    assert node.title == "1. Introduction"
    assert node.level == 1
    assert len(node.content) == 2
    assert len(node.subsections) == 0

def test_pdf_parser_heuristics():
    parser = LayoutAwarePDFParser(
        paragraph_delta_y=12.0,
        font_gamma_h1=1.5,
        font_gamma_h2=1.2
    )
    assert parser.paragraph_delta_y == 12.0
    assert parser.font_gamma_h1 == 1.5
    assert parser.font_gamma_h2 == 1.2
