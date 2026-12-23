"""Собирает курсовую в LaTeX по шаблону кафедры (github.com/kalitvin/tim_coursework_template, вариант XeLaTeX).

Стилевой файл шаблона timcw.sty и логотип копируются без изменений; main.tex строится по образцу main.tex шаблона
(\\cwtitle, \\intro, \\chapter[Глава \\thechapter. …]{…}, \\section, \\conclusion, thebibliography, \\applications).
Текст — тот же, что и для Word-версии (content.py). Результат: ml/report/tim/ (main.tex, timcw.sty, tim-logo.png,
img/, forms/) и main.pdf, если установлен XeLaTeX. Папку tim/ можно целиком загрузить в Overleaf (компилятор XeLaTeX).

    python report/build_tim.py [--template путь_к_шаблону/XeLaTeX] [--no-compile]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import content
from build_tex import esc, inline

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
OUT_DIR = ROOT / "report" / "tim"
IMG = OUT_DIR / "img"
TEMPLATE_FILES = ("timcw.sty", "tim-logo.png")

# титульный лист: \cwtitle{тема}{группа}{ФИО}{город и год}{направление}{направленность}
TITLE = dict(group="Д-Э 21-24", author=r"Жаринов К.\,С.", city_year="Москва 2026",
             direction="09.03.02 Информационные системы и технологии",
             profile="Большие данные и машинное обучение", course=3)

PREAMBLE = r"""% !TEX program = xelatex
% Курсовой проект по дисциплине «Методы машинного обучения» — по шаблону кафедры
% (github.com/kalitvin/tim_coursework_template, timcw.sty без изменений).
% Файл сгенерирован ml/report/build_tim.py из ml/report/content.py — правки текста вносить туда.
\documentclass[14pt,a4paper]{extreport}

\usepackage{fontspec}
\setmainfont{PT Serif}[Ligatures=TeX]
\usepackage{timcw}
\setsansfont{PT Sans}[Ligatures=TeX]
\setmonofont{PT Mono}[Ligatures=TeX]

% ── дополнения к шаблону (в timcw.sty их нет) ──
\usepackage{amsmath,amssymb}
\usepackage{longtable}
\setlength{\intextsep}{8pt plus 2pt minus 2pt}
\setlength{\textfloatsep}{10pt plus 2pt minus 2pt}
\setlength{\floatsep}{8pt plus 2pt minus 2pt}
\setlength{\LTpre}{6pt}
\setlength{\LTpost}{6pt}
\raggedbottom
\clubpenalty=10000
\widowpenalty=10000
\titlespacing*{\chapter}{0pt}{4pt}{18pt}
\setlength{\abovedisplayskip}{6pt plus 2pt}
\setlength{\belowdisplayskip}{6pt plus 2pt}
\setlength{\abovedisplayshortskip}{3pt}
\setlength{\belowdisplayshortskip}{4pt}
\setlength{\cftbeforetoctitleskip}{6pt}
\setlength{\cftaftertoctitleskip}{18pt}
\setlength{\cftbeforechapskip}{14pt}
\usepackage{array}
\usepackage[labelsep=endash]{caption}
\captionsetup[figure]{name=Рисунок,justification=centering}
\captionsetup[table]{name=Таблица,justification=raggedright,singlelinecheck=false,position=top}
\addto\captionsrussian{\renewcommand{\figurename}{Рисунок}\renewcommand{\tablename}{Таблица}}
\graphicspath{{img/}}
% Бланки А4 занимают целый лист и входят в общую нумерацию без печати номера.
\newcommand{\courseform}[1]{%
  \thispagestyle{empty}%
  \AddToHookNext{shipout/background}{%
    \put(0,-\paperheight){\includegraphics[width=\paperwidth,height=\paperheight]{forms/#1.pdf}}}%
  \null\newpage
}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcolumntype{C}[1]{>{\centering\arraybackslash}p{#1}}
% Сквозная нумерация объектов в обеих главах
\counterwithout{figure}{chapter}
\counterwithout{table}{chapter}
\counterwithout{equation}{chapter}
\usepackage{fvextra}
\newcommand{\codesize}{\fontsize{10pt}{10.9pt}\selectfont}
\fvset{fontsize=\codesize,breaklines=true,breakanywhere=true,baselinestretch=1}
\usepackage{xurl}
\usepackage[unicode,hidelinks,bookmarksnumbered]{hyperref}
\urlstyle{same}
% длинные слова («веб-приложения», «HortiCount») не вылезают за поле
\emergencystretch=3em
% подпункты (2.1.1) — так же, как разделы в timcw.sty: по центру, полужирным
\makeatletter
\renewcommand\subsection{%
  \@startsection{subsection}{2}{\z@}%
    {-3.5ex \@plus -1ex \@minus -.2ex}%
    {2.3ex \@plus .2ex}%
    {\centering\bfseries}%
}
\makeatother
% в шаблоне на титуле «Студент 1 курса»
\usepackage{xpatch}
\xpatchcmd{\cwtitle}{Студент 1 курса}{Студент """ + str(TITLE["course"]) + r""" курса}{}{\PackageError{main}{Не удалось поправить курс на титуле}{}}

% В шаблоне \addcontentsline стоит перед заголовком. Якорь создаётся на новой странице.
\renewcommand{\intro}{\chapter*{Введение}\addcontentsline{toc}{chapter}{Введение}}
\renewcommand{\conclusion}{\chapter*{Заключение}\addcontentsline{toc}{chapter}{Заключение}}
\renewcommand{\applications}{\chapter*{Приложения}\addcontentsline{toc}{chapter}{Приложения}}
\begin{document}
\makeatletter
\setlength{\@fptop}{0pt plus 1fil}
\setlength{\@fpsep}{12pt plus 0.1fil}
\setlength{\@fpbot}{0pt plus 1fil}
\makeatother
"""


class TimDoc:
    """Тот же набор действий, что у Word-сборщика, но в конструкциях шаблона кафедры."""

    def __init__(self):
        self.parts: list[str] = []
        self.fig_n = 0
        self.tab_n = 0
        self.images: dict[str, Path] = {}
        self.in_bib = False
        self.in_list = False

    def w(self, s: str):
        self._close_list()
        self.parts.append(s)

    def _close_list(self):
        if self.in_list:
            self.parts.append(r"\end{itemize}" + "\n\n")
            self.in_list = False

    def _close_bib(self):
        if self.in_bib:
            self.parts.append(r"\end{thebibliography}" + "\n")
            self.in_bib = False

    @staticmethod
    def text(s: str) -> str:
        """Абзац → LaTeX; ссылки [1, 5] → \\cite{src1,src5} (номера по порядку \\bibitem совпадают со списком)."""
        s = inline(s.replace("**", ""))
        # Номера в общем тексте служат ключами, в PDF их подставляет LaTeX.
        s = re.sub(r"\b(рисунок|рисунке|рисунка|рисунку) (\d+)\b", r"\1~\\ref{fig:\2}", s, flags=re.I)
        s = re.sub(r"\b(таблица|таблице|таблицы|таблицу) (\d+)\b", r"\1~\\ref{tab:\2}", s, flags=re.I)
        s = re.sub(r"\b(формул[аеуы]) \((\d+)\)", r"\1~\\eqref{eq:\2}", s, flags=re.I)
        # в PT Serif нет греческих букв и стрелки — набираем их формулой
        for ch, tex in (("τ", r"\(\tau\)"), ("ν", r"\(\nu\)"), ("ρ", r"\(\rho\)"), ("→", r"\(\rightarrow\)"),
                        ("∈", r"\(\in\)")):
            s = s.replace(ch, tex)
        return re.sub(r"\[(\d+(?:,\s*\d+)*)\]",
                      lambda m: r"\cite{" + ",".join("src" + x.strip() for x in m.group(1).split(",")) + "}", s)

    def heading(self, text, level, structural=False):
        self._close_bib()
        low = text.lower()
        if structural and low.startswith("введение"):
            self.w("\n\\newpage\n\\intro\n\n")
        elif structural and low.startswith("заключение"):
            self.w("\n\\clearpage\n\\conclusion\n\n")
        elif structural and low.startswith("список"):
            self.w("\n\\newpage\n\\centeredrefname\n\\clearpage\n\\phantomsection\n"
                   "\\addcontentsline{toc}{chapter}{Список использованных источников}\n"
                   "\\begin{thebibliography}{99}\n")
            self.in_bib = True
        elif level == 1:
            title = esc(text.split(" ", 1)[1])
            self.w(f"\n\\newpage\n\\chapter[Глава \\thechapter. {title}]{{{title}}}\n\n")
        else:
            title = esc(re.sub(r"^\d+(?:\.\d+)+ ", "", text))
            self.w(f"\n\\{'section' if level == 2 else 'subsection'}{{{title}}}\n\n")

    def para(self, text, indent=True, **_):
        if self.in_bib:
            m = re.match(r"(\d+)\. (.*)", text, re.S)
            self.parts.append(f"\\bibitem{{src{m.group(1)}}} " + inline(m.group(2)) + "\n")
            return
        self.w(("" if indent else r"\noindent ") + self.text(text) + "\n\n")

    def bullets(self, items):
        self._close_list()
        self.parts.append(r"\begin{itemize}\setlength{\itemsep}{0pt}\setlength{\parsep}{0pt}\setlength{\parskip}{0pt}" + "\n")
        for it in items:
            self.parts.append(r"\item " + self.text(it) + "\n")
        self.in_list = True

    def formula(self, text, num=None, tex=None):
        self.w(r"\begin{equation}" + rf"\label{{eq:{num}}}" + "\n  " + (tex or esc(text)) + "\n" + r"\end{equation}" + "\n")

    def where(self, text):
        self.w(r"\noindent " + self.text(text) + "\n\n")

    def figure(self, path, caption, width_cm=16):
        self.fig_n += 1
        path = Path(path)
        name = path.name if path.parent.name != "app" else "app_" + path.name
        self.images[name] = path
        # Обе карточки бригадира помещаются на один лист с подписями.
        if name.startswith("app_brig_"):
            width_cm = 10.4
        elif name.startswith("app_agro_"):
            width_cm = 11.6
        self.w("\\begin{figure}[!htb]\n\\centering\n"
               f"\\includegraphics[width={min(width_cm, 16.5)}cm]{{{name}}}\n"
               f"\\caption{{{self.text(caption)}}}\\label{{fig:{self.fig_n}}}\n\\end{{figure}}\n\n")

    def table(self, caption, header, rows, widths=None, size=12):
        self.tab_n += 1
        n = len(header)
        widths = widths or [16.5 / n] * n
        k = min(1.0, (16.6 - 0.45 * n) / sum(widths))  # ширина текста по шаблону: 21 − 3 − 1 = 17 см
        cols = "|".join((f"L{{{w * k:.2f}cm}}" if i == 0 else f"C{{{w * k:.2f}cm}}") for i, w in enumerate(widths))
        font = r"\footnotesize" if size <= 11 else r"\small"
        spec = "{|" + cols + "|}"
        title = r"\caption{" + self.text(caption) + rf"}}\label{{tab:{self.tab_n}}}"
        head = " & ".join(r"\hspace{0pt}\textbf{" + inline(str(h)) + "}" for h in header) + r" \\ \hline"
        body = [" & ".join(inline(str(v)) for v in row) + r" \\ \hline" for row in rows]
        if len(rows) >= 10:
            # При переносе высокой таблицы повторяем шапку и номер.
            lines = [r"\begin{singlespacing}", font, r"\begin{longtable}" + spec,
                     title + r" \\ \hline", head, r"\endfirsthead",
                     rf"\multicolumn{{{n}}}{{r}}{{Продолжение таблицы~\thetable}} \\ \hline",
                     head, r"\endhead", *body, r"\end{longtable}", r"\end{singlespacing}", ""]
        else:
            lines = [r"\begin{table}[!htb]", title, r"\centering", font,
                     r"\begin{singlespacing}", r"\begin{tabular}" + spec, r"\hline",
                     head, *body, r"\end{tabular}", r"\end{singlespacing}", r"\end{table}", ""]
        self.w("\n".join(lines) + "\n")

    def code(self, text, size=9):
        self.w("\\begin{Verbatim}\n" + text.rstrip() + "\n\\end{Verbatim}\n")

    def appendix(self, letter, title):
        self._close_bib()
        self.w("\n\\newpage\n\\applications\n\n"
               f"{{\\centering\\bfseries Приложение {letter}. {esc(title)}\\par}}\n\\bigskip\n\n")

    def page_break(self):
        self.w("\\newpage\n")

    def finish(self) -> str:
        self._close_list()
        self._close_bib()
        return "".join(self.parts)


def title_block() -> str:
    t = TITLE
    return ("\\begin{singlespacing}\n"
            "% Титульный лист: #1 – тема, #2 – группа, #3 – ФИО, #4 – город и год, #5 – направление, #6 – направленность\n"
            "% тема в три строки: даём титулу запас, чтобы «Москва 2026» не уехала на следующую страницу\n"
            "\\enlargethispage{2\\baselineskip}\n"
            f"\\cwtitle{{{esc(content.TOPIC)}}}{{{t['group']}}}{{{t['author']}}}{{{t['city_year']}}}"
            f"{{{t['direction']}}}{{{t['profile']}}}\n"
            "\\newpage\n\n"
            "\\courseform{Задание}\n"
            "\\courseform{Рецензия}\n\n"
            "\\renewcommand{\\contentsname}{\\hfill Содержание\\hfill}\n\n"
            "\\hypersetup{linktoc=all}\\tableofcontents\n"
            "\\end{singlespacing}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default=str(ROOT / "report" / "tim_template" / "XeLaTeX"),
                    help="папка XeLaTeX из шаблона кафедры (timcw.sty, tim-logo.png)")
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()
    tpl = Path(args.template)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for f in TEMPLATE_FILES:
        src = tpl / f
        if src.exists():
            shutil.copyfile(src, OUT_DIR / f)
        elif not (OUT_DIR / f).exists():
            raise SystemExit(f"нет {f}: укажите --template (папка XeLaTeX из tim_coursework_template)")

    S = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    doc = TimDoc()
    content.write(doc, S, RES, FIG)
    IMG.mkdir(exist_ok=True)
    for name, src in doc.images.items():
        shutil.copyfile(src, IMG / name)

    tex = PREAMBLE + title_block() + doc.finish() + "\n\\end{document}\n"
    (OUT_DIR / "main.tex").write_text(tex, encoding="utf-8")
    print("main.tex:", OUT_DIR / "main.tex", "| рисунков:", doc.fig_n, "| таблиц:", doc.tab_n)
    if args.no_compile:
        return

    miktex = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64" / "xelatex.exe"
    xelatex = shutil.which("xelatex") or (str(miktex) if miktex.exists() else None)
    if not xelatex:
        print("XeLaTeX не найден — скомпилируйте папку tim/ в Overleaf (компилятор XeLaTeX)")
        return
    for _ in range(3):
        r = subprocess.run([xelatex, "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=OUT_DIR,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            print(r.stdout[-3000:])
            raise SystemExit("ошибка компиляции, см. tim/main.log")
    print("PDF:", OUT_DIR / "main.pdf")


if __name__ == "__main__":
    main()
