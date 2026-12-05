"""Допоміжний клас для формування звітів у форматі .docx (python-docx) за вимогами до студентських звітів."""
import ast
import os

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FONT = "Times New Roman"
MONO = "Consolas"


def num(x, nd=2):
    """Число в українському форматі: кома як десятковий роздільник, пробіл між тисячами."""
    s = f"{x:,.{nd}f}".replace(",", " ").replace(".", ",")
    return s


def extract_source(path, *names):
    """Повертає вихідний код вказаних функцій/класів з файлу (для фрагментів лістингів)."""
    src = open(path, encoding="utf-8").read()
    lines = src.splitlines()
    tree = ast.parse(src)
    parts = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            start = node.lineno - 1 - len(node.decorator_list)
            parts.append("\n".join(lines[start:node.end_lineno]))
    return "\n\n".join(parts)


class Report:
    def __init__(self):
        self.doc = Document()
        self.chapter = 0
        self.fig_n = 0
        self.tab_n = 0
        self.lst_n = 0
        self._setup()

    # ---------- налаштування документа ----------
    def _setup(self):
        sec = self.doc.sections[0]
        sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
        sec.left_margin, sec.right_margin = Cm(3.0), Cm(1.5)
        sec.top_margin, sec.bottom_margin = Cm(2.0), Cm(2.0)

        st = self.doc.styles["Normal"]
        st.font.name = FONT
        st.font.size = Pt(14)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        pf = st.paragraph_format
        pf.line_spacing = 1.5
        pf.space_after = Pt(0)
        pf.space_before = Pt(0)

        for name, size in [("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 14)]:
            h = self.doc.styles[name]
            h.font.name = FONT
            h.font.size = Pt(size)
            h.font.bold = True
            h.font.italic = False
            h.font.color.rgb = RGBColor(0, 0, 0)
            rpr = h.element.get_or_add_rPr()
            rfonts = rpr.find(qn("w:rFonts"))
            if rfonts is None:
                rfonts = OxmlElement("w:rFonts")
                rpr.append(rfonts)
            for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
                rfonts.set(qn(attr), FONT)
            # шрифти теми (Calibri Light) мають пріоритет над явними — прибираємо їх
            for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
                rfonts.attrib.pop(qn(attr), None)
            h.paragraph_format.space_before = Pt(12)
            h.paragraph_format.space_after = Pt(12)
            h.paragraph_format.line_spacing = 1.5
            h.paragraph_format.keep_with_next = True


    def _page_number_footer(self, section):
        section.footer.is_linked_to_previous = False
        p = section.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        self._field(p, "PAGE")

    @staticmethod
    def _field(paragraph, instr):
        run = paragraph.add_run()
        for tag, text in [("begin", None), (None, instr), ("separate", None), ("end", None)]:
            if tag:
                el = OxmlElement("w:fldChar")
                el.set(qn("w:fldCharType"), tag)
            else:
                el = OxmlElement("w:instrText")
                el.set(qn("xml:space"), "preserve")
                el.text = text
            run._r.append(el)
        return run

    # ---------- службові ----------
    def _para(self, text="", align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=True, bold=False, size=None,
              italic=False, space_after=0, keep_next=False):
        p = self.doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.first_line_indent = Cm(1.25) if indent else Cm(0)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.keep_with_next = keep_next
        if text:
            self._runs(p, text, bold=bold, size=size, italic=italic)
        return p

    @staticmethod
    def _runs(p, text, bold=False, size=None, italic=False):
        """Простий розмічувач: **жирний**, `моно`, [[заповнити]] — жовте виділення."""
        import re
        for part in re.split(r"(\*\*.+?\*\*|`.+?`|\[\[.+?\]\])", text):
            if not part:
                continue
            if part.startswith("**"):
                r = p.add_run(part[2:-2])
                r.bold = True
            elif part.startswith("`"):
                r = p.add_run(part[1:-1])
                r.font.name = MONO
                r.font.size = Pt(12)
            elif part.startswith("[["):
                r = p.add_run(part[2:-2])
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            else:
                r = p.add_run(part)
            if bold:
                r.bold = True
            if italic:
                r.italic = True
            if size:
                r.font.size = Pt(size)
        return p

    # ---------- публічний API ----------
    def title_page(self, project_no, topic):
        c = WD_ALIGN_PARAGRAPH.CENTER
        self._para("МІНІСТЕРСТВО ОСВІТИ І НАУКИ УКРАЇНИ", c, False)
        self._para("Львівський національний університет імені Івана Франка", c, False)
        self._para("Кафедра системного проєктування", c, False)
        for _ in range(4):
            self._para("", c, False)
        self._para("ЗВІТ", c, False, bold=True, size=18)
        self._para(f"про виконання індивідуального проєкту № {project_no}", c, False)
        self._para("з навчальної дисципліни", c, False)
        self._para("«Проєкт з розробки системи аналізу даних»", c, False, bold=True)
        self._para("спеціальність 122 «Комп’ютерні науки»", c, False)
        self._para(f"на тему: «{topic}»", c, False, bold=True)
        for _ in range(4):
            self._para("", c, False)
        r = WD_ALIGN_PARAGRAPH.LEFT
        for line in ["Виконав:", "студент групи ФеІ-46", "Литвин Юрій", "",
                     "Перевірив:", "проф. Павлишенко Б. М."]:
            p = self._para(line, r, False)
            p.paragraph_format.left_indent = Cm(9.5)
        for _ in range(2):
            self._para("", c, False)
        self._para("Львів – 2026", c, False)

        # нова секція з нумерацією сторінок
        sec = self.doc.add_section(WD_SECTION.NEW_PAGE)
        self._page_number_footer(sec)
        self.doc.sections[0].different_first_page_header_footer = True

    def toc(self):
        self._para("ЗМІСТ", WD_ALIGN_PARAGRAPH.CENTER, False, bold=True, space_after=12)
        p = self.doc.add_paragraph()
        # поле змісту заповнює MS Word у finalize.ps1
        self._field(p, 'TOC \\o "1-2" \\h \\z \\u')
        self.page_break()

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def h1(self, text, numbered=True, new_page=True):
        if new_page and len(self.doc.paragraphs) > 0:
            self.page_break()
        if numbered:
            self.chapter += 1
            self.fig_n = self.tab_n = self.lst_n = 0
            text = f"{self.chapter} {text}"
        h = self.doc.add_heading(text, level=1)
        h.alignment = WD_ALIGN_PARAGRAPH.CENTER if not numbered else WD_ALIGN_PARAGRAPH.LEFT
        h.paragraph_format.first_line_indent = Cm(0 if not numbered else 1.25)
        return h

    def h2(self, text):
        self._h2_n = getattr(self, "_h2_n", {})
        self._h2_n[self.chapter] = self._h2_n.get(self.chapter, 0) + 1
        h = self.doc.add_heading(f"{self.chapter}.{self._h2_n[self.chapter]} {text}", level=2)
        h.paragraph_format.first_line_indent = Cm(1.25)
        return h

    def p(self, text):
        return self._para(text)

    def bullets(self, items, marker="–"):
        for it in items:
            p = self._para("", indent=False)
            p.paragraph_format.left_indent = Cm(1.25)
            p.paragraph_format.first_line_indent = Cm(-0.6)
            self._runs(p, f"{marker} {it}")

    def numbered(self, items):
        for i, it in enumerate(items, 1):
            p = self._para("", indent=False)
            p.paragraph_format.left_indent = Cm(1.25)
            p.paragraph_format.first_line_indent = Cm(-0.6)
            self._runs(p, f"{i}) {it}")

    def formula(self, text, number=None):
        p = self._para("", WD_ALIGN_PARAGRAPH.CENTER, False, space_after=6)
        r = p.add_run(text)
        r.italic = True
        r.font.name = "Cambria Math"
        if number:
            p.add_run(f"     ({number})")
        return p

    def next_fig(self):
        return f"{self.chapter}.{self.fig_n + 1}"

    def next_tab(self):
        return f"{self.chapter}.{self.tab_n + 1}"

    def next_lst(self):
        return f"{self.chapter}.{self.lst_n + 1}"

    def figure(self, path, caption, width_cm=16.0):
        self.fig_n += 1
        p = self._para("", WD_ALIGN_PARAGRAPH.CENTER, False, keep_next=True)
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.line_spacing = 1.0
        p.add_run().add_picture(path, width=Cm(width_cm))
        cap = self._para(f"Рисунок {self.chapter}.{self.fig_n} – {caption}", WD_ALIGN_PARAGRAPH.CENTER, False,
                         space_after=8)
        cap.paragraph_format.line_spacing = 1.0
        for r in cap.runs:
            r.font.size = Pt(12)

    def table(self, header, rows, caption, widths=None, font_size=11):
        self.tab_n += 1
        cap = self._para(f"Таблиця {self.chapter}.{self.tab_n} – {caption}", WD_ALIGN_PARAGRAPH.LEFT, False,
                         keep_next=True)
        cap.paragraph_format.space_before = Pt(6)
        t = self.doc.add_table(rows=1, cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, h in enumerate(header):
            cell = t.rows[0].cells[i]
            cell.text = ""
            self._cell_text(cell, str(h), bold=True, size=font_size, center=True)
            shd = OxmlElement("w:shd")
            shd.set(qn("w:val"), "clear")
            shd.set(qn("w:color"), "auto")
            shd.set(qn("w:fill"), "D9E2F3")
            cell._tc.get_or_add_tcPr().append(shd)
        # стовпці з короткими значеннями (числа, коди) — по центру, з описовим текстом — зліва
        centered = [i > 0 and all(len(str(row[i])) <= 25 for row in rows) for i in range(len(header))]
        for row in rows:
            cells = t.add_row().cells
            for i, v in enumerate(row):
                self._cell_text(cells[i], str(v), size=font_size, center=centered[i])
        if widths:
            for row in t.rows:
                for i, w in enumerate(widths):
                    row.cells[i].width = Cm(w)
        # заголовок таблиці повторюється на наступній сторінці
        trpr = t.rows[0]._tr.get_or_add_trPr()
        th = OxmlElement("w:tblHeader")
        th.set(qn("w:val"), "true")
        trpr.append(th)
        self._para("", space_after=4)
        return t

    def _cell_text(self, cell, text, bold=False, size=11, center=False):
        p = cell.paragraphs[0]
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.0
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
        self._runs(p, text, bold=bold, size=size)

    def code(self, text, caption=None, size=9):
        if caption:
            self.lst_n += 1
            cap = self._para(f"Лістинг {self.chapter}.{self.lst_n} – {caption}", WD_ALIGN_PARAGRAPH.LEFT, False,
                             keep_next=True)
            cap.paragraph_format.space_before = Pt(6)
        lines = text.rstrip("\n").split("\n")
        for i, line in enumerate(lines):
            p = self.doc.add_paragraph()
            pf = p.paragraph_format
            pf.line_spacing = 1.0
            pf.first_line_indent = Cm(0)
            pf.space_after = Pt(0)
            pf.keep_with_next = i < len(lines) - 1 and len(lines) < 30
            pPr = p._p.get_or_add_pPr()
            shd = OxmlElement("w:shd")
            shd.set(qn("w:val"), "clear")
            shd.set(qn("w:color"), "auto")
            shd.set(qn("w:fill"), "F2F2F2")
            pPr.append(shd)
            r = p.add_run(line if line else " ")
            r.font.name = MONO
            r._element.rPr.rFonts.set(qn("w:eastAsia"), MONO)
            r.font.size = Pt(size)
        self._para("", space_after=4)

    def references(self, items):
        for i, it in enumerate(items, 1):
            p = self._para("", indent=False)
            p.paragraph_format.left_indent = Cm(0.75)
            p.paragraph_format.first_line_indent = Cm(-0.75)
            self._runs(p, f"{i}. {it}")

    def appendix(self, letter, title):
        self.page_break()
        self.chapter = letter
        self.fig_n = self.tab_n = self.lst_n = 0
        h = self.doc.add_heading(f"ДОДАТОК {letter}", level=1)
        h.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._para(title, WD_ALIGN_PARAGRAPH.CENTER, False, bold=True, space_after=6)

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.doc.save(path)
