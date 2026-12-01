"""Собирает текст курсовой (Word) по образцу оформления кафедры.

Берёт прошлую курсовую как шаблон (титул, поля, стили, шрифты), меняет на титуле дисциплину и тему, ставит новое
оглавление (Word обновит его при открытии) и пишет главы. Все числа — из ml/results (их считает ноутбук), рисунки —
из ml/figures. Перезапуск после пересчёта ноутбука обновляет цифры в тексте.

    python report/build_docx.py [--template путь_к_образцу.docx] [--out путь.docx]
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

import content

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
TEMPLATE = Path(r"D:\2_курс_2_сем\БД\Курсовой проект - Жаринов Д-Э-21-24.docx")
OUT = ROOT / "report" / "Курсовая_ML_Жаринов.docx"
W = qn


TEXT_WIDTH_CM = 16.5  # А4: 21 см минус поля 3 и 1,5 см (ГОСТ 7.32-2017, п. 6.1.1)
NBSP = " "


def typo(text: str) -> str:
    """Одно правило тире: короткое «–» (так принято на кафедре) с неразрывным пробелом перед ним, чтобы строка
    не начиналась с тире, — в тексте, подписях, перечислениях и библиографии; в диапазонах чисел — без пробелов."""
    text = re.sub(r"(\d) [–—] (\d)", r"\1–\2", text)
    text = re.sub(r"^[–—] ", "– ", text)
    return re.sub(r" [–—] ", NBSP + "– ", text)


class Doc:
    def __init__(self, template: Path):
        self.d = Document(str(template))
        self.fig_n = 0
        self.tab_n = 0
        self.body = self.d.element.body

    # ─── титул ───
    def retitle(self, replacements: list[tuple[str, str]]):
        """Замены на титуле: текст в надписях лежит дважды (mc:Choice и mc:Fallback) и разбит на runs —
        в каждом w:p собираем его текст, и если в нём есть старая строка, кладём новый текст в первый w:t."""
        for p in self.body.iter(W("w:p")):
            ts = [t for t in p.iter(W("w:t")) if next(t.iterancestors(W("w:p"))) is p]
            full = "".join(t.text or "" for t in ts)
            for old, new in replacements:
                if old in full:
                    full = full.replace(old, new)
                    ts[0].text = full
                    for t in ts[1:]:
                        t.text = ""

    def no_number_on_title(self):
        """Титульный лист входит в нумерацию, но номер на нём не ставится (ГОСТ 7.32-2017, п. 6.3.2):
        «особый колонтитул для первой страницы» — пустой."""
        sect = self.body.find(W("w:sectPr"))
        if sect.find(W("w:titlePg")) is None:
            tp = OxmlElement("w:titlePg")
            # titlePg должен идти после pgNumType/cols/formProt… — ставим перед docGrid/вконец по схеме
            after = [W(t) for t in ("w:docGrid", "w:printerSettings", "w:sectPrChange")]
            anchor = next((ch for ch in sect if ch.tag in after), None)
            if anchor is not None:
                anchor.addprevious(tp)
            else:
                sect.append(tp)

    def cut_after_title(self):
        """Удаляет всё после титула (старое оглавление и текст), оставляя параметры раздела (sectPr)."""
        children = list(self.body.iterchildren())
        sdt = next(i for i, ch in enumerate(children) if ch.tag == W("w:sdt"))
        for ch in children[sdt:]:
            if ch.tag != W("w:sectPr"):
                self.body.remove(ch)

    def toc(self):
        """СОДЕРЖАНИЕ — полем TOC; Word заполняет его при открытии (updateFields)."""
        p = self.d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_after = Pt(12)
        self._font(p.add_run("СОДЕРЖАНИЕ"), 14, bold=True)
        p = self.d.add_paragraph()
        r = p.add_run()
        for kind, txt in (("begin", None), (None, ' TOC \\o "1-3" \\h \\z \\u '), ("separate", None)):
            if kind:
                fc = OxmlElement("w:fldChar")
                fc.set(W("w:fldCharType"), kind)
                if kind == "begin":
                    fc.set(W("w:dirty"), "true")
                r._r.append(fc)
            else:
                it = OxmlElement("w:instrText")
                it.set(qn("xml:space"), "preserve")
                it.text = txt
                r._r.append(it)
        self._font(p.add_run("Содержание обновится при открытии файла (или F9 по нему)."), 12)
        r3 = p.add_run()
        fc = OxmlElement("w:fldChar")
        fc.set(W("w:fldCharType"), "end")
        r3._r.append(fc)
        settings = self.d.settings.element
        uf = settings.find(W("w:updateFields"))
        if uf is None:
            uf = OxmlElement("w:updateFields")
            settings.append(uf)
        uf.set(W("w:val"), "true")

    # ─── блоки текста ───
    @staticmethod
    def _font(run, size=14, bold=False, italic=False, mono=False):
        run.font.name = "Courier New" if mono else "Times New Roman"
        run._r.get_or_add_rPr().get_or_add_rFonts().set(W("w:eastAsia"), run.font.name)
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = RGBColor(0, 0, 0)

    def _runs(self, p, text, size=14, italic=False):
        """**жирный** и нижние индексы _{...} внутри абзаца."""
        for i, part in enumerate(text.split("**")):
            for j, piece in enumerate(re.split(r"_\{([^}]*)\}", part)):
                if piece:
                    r = p.add_run(piece)
                    self._font(r, size, bold=i % 2 == 1, italic=italic)
                    r.font.subscript = j % 2 == 1 or None

    def heading(self, text, level, structural=False):
        """ГОСТ 7.32-2017, п. 6.2: заголовки структурных элементов (СОДЕРЖАНИЕ, ВВЕДЕНИЕ, ЗАКЛЮЧЕНИЕ, СПИСОК
        ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ, ПРИЛОЖЕНИЕ) — прописными буквами по центру, полужирным; заголовки разделов и
        подразделов — с абзацного отступа, с прописной буквы, полужирным, без точки в конце. Каждый раздел и
        структурный элемент начинается с новой страницы."""
        p = self.d.add_paragraph(style=f"Heading {level}")
        pf = p.paragraph_format
        if structural:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pf.first_line_indent = Cm(0)
            text = text.upper()
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pf.first_line_indent = Cm(1.25)
        pf.left_indent = Cm(0)
        pf.page_break_before = level == 1
        pf.space_before, pf.space_after = Pt(0 if level == 1 else 12), Pt(12)
        pf.line_spacing = 1.5
        pf.keep_with_next = True
        self._font(p.add_run(text), 14, bold=True)
        return p

    def para(self, text, indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=14, italic=False, spacing=1.5):
        """Основной текст: Times New Roman 14, интервал 1,5, абзацный отступ 1,25 см, по ширине."""
        p = self.d.add_paragraph()
        p.alignment = align
        pf = p.paragraph_format
        pf.first_line_indent = Cm(1.25) if indent else Cm(0)
        pf.left_indent = Cm(0)
        pf.line_spacing = spacing
        pf.space_before = pf.space_after = Pt(0)
        self._runs(p, typo(text), size, italic)
        return p

    def bullets(self, items):
        """Перечисление (ГОСТ 7.32-2017, п. 6.5): тире перед элементом, с абзацного отступа."""
        for it in items:
            self.para("— " + it)

    def formula(self, text, num=None, tex=None):  # tex — запись для LaTeX-версии, здесь не нужна
        """Формула по центру строки, номер в круглых скобках у правого края (ГОСТ 7.32-2017, п. 6.8)."""
        p = self.d.add_paragraph()
        pf = p.paragraph_format
        pf.first_line_indent = Cm(0)
        pf.left_indent = Cm(0)
        pf.line_spacing = 1.5
        pf.space_before = pf.space_after = Pt(6)
        pf.tab_stops.add_tab_stop(Cm(TEXT_WIDTH_CM / 2), WD_TAB_ALIGNMENT.CENTER)
        pf.tab_stops.add_tab_stop(Cm(TEXT_WIDTH_CM), WD_TAB_ALIGNMENT.RIGHT)
        self._runs(p, "\t" + text, italic=True)
        if num:
            self._font(p.add_run(f"\t({num})"), 14)

    def where(self, text):
        """Пояснение к формуле: со слова «где» без двоеточия, без абзацного отступа (ГОСТ 7.32-2017, п. 6.8.3)."""
        return self.para(text, indent=False)

    def figure(self, path, caption, width_cm=16):
        """Рисунок по центру, подпись под ним по центру: «Рисунок 1 — Название» (ГОСТ 7.32-2017, п. 6.5.5)."""
        self.fig_n += 1
        p = self.d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf = p.paragraph_format
        pf.first_line_indent = Cm(0)
        pf.keep_with_next = True
        pf.space_before = Pt(6)
        p.add_run().add_picture(str(path), width=Cm(width_cm))
        c = self.para(f"Рисунок {self.fig_n} — {caption}", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER, spacing=1.0)
        c.paragraph_format.space_after = Pt(12)
        return self.fig_n

    def table(self, caption, header, rows, widths=None, size=12):
        """Название таблицы над ней слева без отступа: «Таблица 1 — Название» (ГОСТ 7.32-2017, п. 6.6.3)."""
        self.tab_n += 1
        c = self.para(f"Таблица {self.tab_n} — {caption}", indent=False, align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.0)
        c.paragraph_format.keep_with_next = True
        c.paragraph_format.space_before = Pt(6)
        t = self.d.add_table(rows=1, cols=len(header))
        t.style = self.d.styles["Table Grid"]
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, h in enumerate(header):
            cell = t.rows[0].cells[i]
            cell.text = ""
            cell.paragraphs[0].paragraph_format.first_line_indent = Cm(0)
            self._font(cell.paragraphs[0].add_run(typo(str(h))), size, bold=True)
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        for row in rows:
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""
                cells[i].paragraphs[0].paragraph_format.first_line_indent = Cm(0)
                self._font(cells[i].paragraphs[0].add_run(typo(str(v))), size)
                cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
        if widths:
            for row in t.rows:
                for i, w in enumerate(widths):
                    row.cells[i].width = Cm(w)
        trpr = t.rows[0]._tr.get_or_add_trPr()  # повторять шапку на следующей странице
        th = OxmlElement("w:tblHeader")
        th.set(W("w:val"), "true")
        trpr.append(th)
        sp = self.d.add_paragraph()
        sp.paragraph_format.space_after = Pt(6)
        return self.tab_n

    def code(self, text, size=9):
        for line in text.splitlines():
            p = self.d.add_paragraph()
            pf = p.paragraph_format
            pf.space_before = pf.space_after = Pt(0)
            pf.first_line_indent = Cm(0)
            pf.line_spacing = 1.0
            self._font(p.add_run(line if line else " "), size, mono=True)

    def appendix(self, letter, title):
        """ПРИЛОЖЕНИЕ А с новой страницы, по центру; под ним — заголовок приложения (ГОСТ 7.32-2017, п. 6.14)."""
        h = self.heading(f"Приложение {letter}", 1, structural=True)
        h.paragraph_format.space_after = Pt(0)
        p = self.d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_after = Pt(12)
        self._font(p.add_run(title), 14, bold=True)

    def page_break(self):
        self.d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def save(self, out: Path):
        out.parent.mkdir(parents=True, exist_ok=True)
        self.d.save(str(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default=str(TEMPLATE))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    S = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    doc = Doc(Path(args.template))
    doc.retitle(content.TITLE_REPLACEMENTS)
    doc.no_number_on_title()
    doc.cut_after_title()
    doc.toc()
    content.write(doc, S, RES, FIG)
    doc.save(Path(args.out))
    print("сохранено:", args.out, "| рисунков:", doc.fig_n, "| таблиц:", doc.tab_n)


if __name__ == "__main__":
    main()
