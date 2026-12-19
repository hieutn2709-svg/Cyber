"""Đọc văn bản và chia đoạn, giữ nguyên offset trên văn bản trích xuất."""
from archive_utils import require
from pathlib import Path
def read_text(path):
    path=Path(path); ext=path.suffix.lower()
    if ext=='.txt':
        text=path.read_bytes().decode('utf-8-sig')
    elif ext=='.docx':
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph
        d=Document(path); blocks=[]
        for child in d.element.body.iterchildren():
            if child.tag.endswith('}p'): blocks.append(Paragraph(child,d).text)
            elif child.tag.endswith('}tbl'):
                for row in Table(child,d).rows: blocks.append(' | '.join(cell.text for cell in row.cells))
        text='\n'.join(blocks)
    elif ext=='.pdf':
        from pypdf import PdfReader
        pages=[p.extract_text() or '' for p in PdfReader(path).pages]
        require(all(p.strip() for p in pages),'PDF has empty/image-only page; OCR or remove blank pages first')
        text='\n\n'.join(pages)
    else: raise ValueError('Supported: TXT UTF-8, DOCX, PDF text')
    require(bool(text.strip()),'No extracted text')
    return text

def split_for_pilot(text, token_count, max_tokens=256):
    pending=[(0,len(text))]; result=[]
    while pending:
        a,b=pending.pop()
        if token_count(text[a:b])<=max_tokens: result.append((a,b)); continue
        require(b-a>1,'Cannot split text to model token budget')
        mid=(a+b)//2
        # Ưu tiên biên khoảng trắng gần giữa, không xóa ký tự.
        lo=max(a+1,mid-200); hi=min(b-1,mid+200)
        cuts=[j for j in range(lo,hi+1) if text[j-1].isspace()]
        cut=min(cuts,key=lambda j:abs(j-mid)) if cuts else mid
        pending.extend([(cut,b),(a,cut)])
    require(''.join(text[a:b] for a,b in result)==text,'Segmentation coverage error')
    return result