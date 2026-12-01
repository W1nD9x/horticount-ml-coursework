"""Собирает курсовую в LaTeX (XeLaTeX) по ГОСТ 7.32-2017 из того же текста, что и Word-версия (content.py).

Пишет ml/report/latex/main.tex, копирует рисунки в latex/img/ и, если установлен XeLaTeX (MiKTeX/TeX Live),
компилирует main.pdf (два прохода — для содержания). Папку latex/ можно целиком загрузить в Overleaf
(компилятор XeLaTeX).

    python report/build_tex.py [--no-compile]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import content

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
OUT_DIR = ROOT / "report" / "latex"
IMG = OUT_DIR / "img"

PREAMBLE = r"""% Курсовая работа по дисциплине «Методы машинного обучения». Компилировать XeLaTeX (дважды — для содержания).
% Файл сгенерирован ml/report/build_tex.py из ml/report/content.py — правки текста вносить туда.
% Оформление повторяет образец кафедры («Отчёт по практике», 3 курс): поля 30/15/20/20 мм, Times New Roman 14,
% полуторный интервал, отступ 1,25 см, без переносов; главы «Глава N.» 16 pt, подразделы «N.N.» 14 pt — по центру.
\documentclass[a4paper,14pt]{extarticle}

% ── шрифты и язык ──
\usepackage{fontspec}
\setmainfont{Times New Roman}
\setmonofont{Courier New}
\usepackage[english,russian]{babel}
\usepackage{amsmath,amssymb}

% ── поля, интервал, абзац ──
\usepackage[left=30mm,right=15mm,top=20mm,bottom=20mm,footskip=7.5mm]{geometry}
\usepackage{setspace}
\setstretch{1.42}            % «полуторный» интервал Word для Times 14 pt: шаг строки 24,15 pt
\usepackage{indentfirst}
\setlength{\parindent}{1.25cm}
\setlength{\parskip}{0pt}
\usepackage{microtype}
% как в Word по умолчанию: без переносов, выравнивание по ширине
\hyphenpenalty=10000 \exhyphenpenalty=10000
\sloppy\emergencystretch=3em

% ── номер страницы: внизу по центру, 12 pt ──
\usepackage{fancyhdr}
\fancypagestyle{plain}{\fancyhf{}\renewcommand{\headrulewidth}{0pt}%
  \fancyfoot[C]{\fontsize{12}{14}\selectfont\thepage}}
\pagestyle{plain}

% ── рисунки, таблицы, подписи ──
\usepackage{graphicx}
\graphicspath{{img/}}
\usepackage{float}
\usepackage{array,tabularx}
\usepackage[labelsep=endash,font=normalsize]{caption}
\captionsetup[figure]{name=Рисунок,justification=centering,skip=6pt}
\captionsetup[table]{name=Таблица,justification=raggedright,singlelinecheck=false,position=top,skip=4pt}
\addto\captionsrussian{\renewcommand{\figurename}{Рисунок}\renewcommand{\tablename}{Таблица}}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcolumntype{C}[1]{>{\centering\arraybackslash}p{#1}}

% ── формулы: номер в круглых скобках у правого края ──
\numberwithin{equation}{section}
\renewcommand{\theequation}{\arabic{equation}}

% ── код в приложении ──
\usepackage{fvextra}
\fvset{fontsize=\scriptsize,breaklines=true,breakanywhere=true,baselinestretch=1}

% ── заголовки ──
\usepackage{needspace}
% Расстояния замерены по образцу между верхними краями строк: глава → подраздел 81 pt, текст → подраздел 67 pt,
% подраздел → текст 72 pt, ВВЕДЕНИЕ/ЗАКЛЮЧЕНИЕ/Список → текст 30 pt. \addvspace берёт большее из соседних отступов.
% глава: «Глава N. …», 16 pt, полужирный, по центру, с новой страницы
\newcommand{\gostchapter}[1]{%
  \clearpage\phantomsection\addcontentsline{toc}{section}{#1}%
  {\centering\setstretch{1}\fontsize{16}{19}\selectfont\bfseries #1\par}%
  \nopagebreak\addvspace{63pt}}
% подраздел: «N.N. …», 14 pt, полужирный, по центру, одинарный интервал внутри заголовка
\newcommand{\gostsub}[2]{% #1 — subsection|subsubsection
  \par\addvspace{50pt}\Needspace*{5\baselineskip}\phantomsection\addcontentsline{toc}{#1}{#2}%
  {\centering\setstretch{1}\bfseries #2\par}%
  \nopagebreak\addvspace{48.7pt}}
% структурный элемент (ВВЕДЕНИЕ, ЗАКЛЮЧЕНИЕ, Список использованной литературы, ПРИЛОЖЕНИЕ): 16 pt по центру
\newcommand{\gostpart}[1]{%
  \clearpage\phantomsection\addcontentsline{toc}{section}{#1}%
  {\centering\setstretch{1}\fontsize{16}{19}\selectfont\bfseries #1\par}\addvspace{5.5pt}}
% пункт списка: маркер (или номер) на абзацном отступе, текст с 2,5 см, перенос строк — от поля
\newcommand{\gostitem}[1]{\par\noindent\hspace*{1.25cm}\makebox[1.25cm][l]{#1}}

% ── содержание: «Содержание» обычным 14 pt по центру; строки через одинарный интервал + 5 pt ──
\usepackage{tocloft}
\makeatletter
\renewcommand{\@cftmaketoctitle}{{\centering\contentsname\par}\vspace{-3.6pt}}
\makeatother
\renewcommand{\cftsecfont}{\normalfont}
\renewcommand{\cftsecpagefont}{\normalfont}
\renewcommand{\cftsecleader}{\cftdotfill{\cftdotsep}}
\renewcommand{\cftdotsep}{0.5}
\setlength{\cftbeforesecskip}{4.2pt}
\setlength{\cftbeforesubsecskip}{4.2pt}
\setlength{\cftbeforesubsubsecskip}{4.2pt}
\setlength{\cftsecindent}{0pt}
\setlength{\cftsubsecindent}{0.35cm}
\setlength{\cftsubsubsecindent}{0.7cm}
\setlength{\cftsecnumwidth}{0pt}
\setlength{\cftsubsecnumwidth}{0pt}
\setlength{\cftsubsubsecnumwidth}{0pt}

\usepackage[hidelinks]{hyperref}
\usepackage{xurl}
\urlstyle{same}

\begin{document}
"""


def esc(text: str) -> str:
    """Экранирование спецсимволов LaTeX в обычном тексте."""
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(rep.get(c, c) for c in text)


def typo(text: str) -> str:
    """Те же правила тире, что и в Word-версии: короткое «–» с неразрывным пробелом перед ним; в диапазонах чисел —
    без пробелов. В LaTeX неразрывный пробел — «~»."""
    text = re.sub(r"(\d) [–—] (\d)", r"\1–\2", text)
    text = re.sub(r"^[–—] ", "– ", text)
    text = re.sub(r" [–—] ", " – ", text)
    return text


def inline(text: str) -> str:
    """Текст абзаца → LaTeX: тире, **жирный**, нижние индексы x_{i} → $x_{i}$, URL, неразрывные пробелы."""
    text = typo(text)
    out = []
    for i, part in enumerate(text.split("**")):
        pieces = []
        # формульные куски: ŷ_{i}, y_{i}, p_{i}, h_{m}, F_{m}, L_{τ}
        for j, piece in enumerate(re.split(r"((?:ŷ|[A-Za-z])_\{[^}]*\})", part)):
            if j % 2:
                base, sub = piece.split("_{", 1)
                base = r"\hat{y}" if base == "ŷ" else base
                pieces.append(f"${base}_{{{sub[:-1]}}}$")
            else:
                s = esc(piece)
                s = re.sub(r"URL: (\S+)", lambda m: r"URL: \url{" + m.group(1).replace(r"\_", "_") + "}", s)
                s = re.sub(r"(\d) (\d{3})(?!\d)", r"\1\\,\2", s)  # 70 555 → 70\,555
                s = re.sub(r"(\d) (\d{3})(?!\d)", r"\1\\,\2", s)
                pieces.append(s.replace(" ", "~"))
        chunk = "".join(pieces)
        out.append(r"\textbf{" + chunk + "}" if i % 2 else chunk)
    return "".join(out)


class TexDoc:
    def __init__(self):
        self.parts: list[str] = []
        self.fig_n = 0
        self.tab_n = 0
        self.images: dict[str, Path] = {}

    def w(self, s: str):
        self.parts.append(s)

    # ─── тот же набор действий, что у Word-сборщика ───
    def heading(self, text, level, structural=False):
        """Как в образце кафедры: ВВЕДЕНИЕ/ЗАКЛЮЧЕНИЕ — прописными, «Список использованной литературы» — строчными;
        главы — «Глава N. Название», подразделы — «N.N. Название» (точка после номера)."""
        self.literature = structural and text.lower().startswith("список")
        if structural:
            title = "Список использованной литературы" if self.literature else text.upper()
            self.w("\n" + r"\gostpart{" + esc(title) + "}\n")
        elif level == 1:
            num, title = text.split(" ", 1)
            self.w("\n" + r"\gostchapter{" + esc(f"Глава {num}. {title}") + "}\n")
        else:
            title = re.sub(r"^(\d+(?:\.\d+)+) ", r"\1. ", text)
            self.w("\n" + rf"\gostsub{{{'subsection' if level == 2 else 'subsubsection'}}}{{{esc(title)}}}" + "\n")

    def para(self, text, indent=True, **_):
        m = re.match(r"(\d+)\. (.*)", text, re.S) if getattr(self, "literature", False) else None
        if m:  # источник: номер на абзацном отступе, как нумерованный список в образце
            self.w(r"\gostitem{" + m.group(1) + ".}" + inline(m.group(2)) + "\n\n")
            return
        self.w(("" if indent else r"\noindent ") + inline(text) + "\n\n")

    def bullets(self, items):
        for it in items:  # маркер «•» на абзацном отступе, как в образце
            self.w(r"\gostitem{•}" + inline(it) + "\n\n")

    def formula(self, text, num=None, tex=None):
        body = tex or esc(text)
        self.w(r"\begin{equation}" + "\n  " + body + "\n" + r"\end{equation}" + "\n")

    def where(self, text):
        self.w(r"\noindent " + inline(text) + "\n\n")

    def figure(self, path, caption, width_cm=16):
        self.fig_n += 1
        path = Path(path)
        name = path.name if path.parent.name != "app" else "app_" + path.name
        self.images[name] = path
        self.w("\n" + r"\begin{figure}[H]" + "\n" + r"\centering" + "\n"
               + rf"\includegraphics[width={min(width_cm, 16.5)}cm]{{{name}}}" + "\n"
               + r"\caption{" + inline(caption) + "}\n" + r"\end{figure}" + "\n\n")

    def table(self, caption, header, rows, widths=None, size=12):
        self.tab_n += 1
        n = len(header)
        widths = widths or [16.5 / n] * n
        # ширина строки 16,5 см минус поля ячеек (2×\tabcolsep ≈ 0,42 см на колонку) и линии
        k = min(1.0, (16.4 - 0.45 * n) / sum(widths))
        cols = "|".join((f"L{{{w * k:.2f}cm}}" if i == 0 else f"C{{{w * k:.2f}cm}}")
                        for i, w in enumerate(widths))
        font = r"\small" if size <= 12 else ""
        if size <= 11:
            font = r"\footnotesize"
        lines = [r"\begin{table}[H]", r"\caption{" + inline(caption) + "}", r"\centering", font,
                 r"\setstretch{1.0}", r"\begin{tabular}{|" + cols + "|}", r"\hline",
                 " & ".join(r"\textbf{" + inline(str(h)) + "}" for h in header) + r" \\ \hline"]
        for row in rows:
            lines.append(" & ".join(inline(str(v)) for v in row) + r" \\ \hline")
        lines += [r"\end{tabular}", r"\end{table}", ""]
        self.w("\n".join(lines) + "\n")

    def code(self, text, size=9):
        self.w(r"\begin{Verbatim}" + "\n" + text.rstrip() + "\n" + r"\end{Verbatim}" + "\n")

    def appendix(self, letter, title):
        self.w("\n" + r"\clearpage\phantomsection"
               + rf"\addcontentsline{{toc}}{{section}}{{ПРИЛОЖЕНИЕ {letter}. {esc(title)}}}"
               + "\n" + rf"{{\centering\setstretch{{1}}\fontsize{{16}}{{19}}\selectfont\bfseries ПРИЛОЖЕНИЕ {letter}\par"
               + "\n" + rf"\fontsize{{14}}{{17}}\selectfont {esc(title)}\par}}\addvspace{{12pt}}" + "\n\n")

    def page_break(self):
        self.w(r"\clearpage" + "\n")


def title_page(topic: str) -> str:
    """Титульный лист — как в образце кафедры (без номера страницы, но в нумерации)."""
    return r"""
\begin{titlepage}
\setstretch{1.0}
\noindent\begin{minipage}[c]{2.6cm}\includegraphics[width=2.4cm]{logo.jpeg}\end{minipage}%
\begin{minipage}[c]{\dimexpr\linewidth-2.6cm}\centering
{\footnotesize\bfseries МИНИСТЕРСТВО СЕЛЬСКОГО ХОЗЯЙСТВА РОССИЙСКОЙ ФЕДЕРАЦИИ\par}
{\scriptsize ФЕДЕРАЛЬНОЕ ГОСУДАРСТВЕННОЕ БЮДЖЕТНОЕ ОБРАЗОВАТЕЛЬНОЕ УЧРЕЖДЕНИЕ ВЫСШЕГО ОБРАЗОВАНИЯ\par}
{\footnotesize\bfseries «РОССИЙСКИЙ ГОСУДАРСТВЕННЫЙ АГРАРНЫЙ УНИВЕРСИТЕТ~–\\ МСХА имени К.А.~ТИМИРЯЗЕВА»\par
(ФГБОУ ВО РГАУ~– МСХА имени К.А.~Тимирязева)\par}
\end{minipage}
\par\vspace{2pt}\noindent\rule{\linewidth}{1.2pt}\\[-0.9\baselineskip]\rule{\linewidth}{0.4pt}

\vspace{1.2cm}
\begin{center}
Институт экономики и управления\par
{\large Кафедра статистики и кибернетики\par}
\vspace{1cm}
{\large Методы машинного обучения\par}
\vspace{1cm}
{\bfseries КУРСОВОЙ ПРОЕКТ\par}
на тему: """ + esc(topic) + r"""\par
\end{center}

\vspace{0.8cm}
\hfill\begin{minipage}{8.2cm}
Выполнил:\\
Студент 3 курса группы Д-Э 21-24\\
Жаринов К.С.\\
Дата регистрации КП\\
на кафедре \underline{\hspace{3cm}}\\[8pt]
Допущен (а) к защите\\[8pt]
Руководитель:\\
\underline{\hspace{7.5cm}}\\
{\scriptsize\hspace*{1.2cm}ученая степень, ученое звание, ФИО}
\end{minipage}

\vspace{0.7cm}
\hfill\begin{minipage}{8.2cm}
\raggedleft Члены комиссии:\par\vspace{4pt}
\raggedright
\underline{\hspace{5.2cm}}\hspace{0.4cm}\underline{\hspace{2cm}}\\
{\scriptsize\hspace*{0.6cm}ученая степень, ученое звание, ФИО\hspace{1.4cm}подпись}\\[4pt]
\underline{\hspace{5.2cm}}\hspace{0.4cm}\underline{\hspace{2cm}}\\
{\scriptsize\hspace*{0.6cm}ученая степень, ученое звание, ФИО\hspace{1.4cm}подпись}\\[4pt]
\underline{\hspace{5.2cm}}\hspace{0.4cm}\underline{\hspace{2cm}}\\
{\scriptsize\hspace*{0.6cm}ученая степень, ученое звание, ФИО\hspace{1.4cm}подпись}
\end{minipage}

\vspace{0.7cm}
\hfill\begin{minipage}{6.4cm}
Оценка \underline{\hspace{4cm}}\\[10pt]
Дата защиты \underline{\hspace{3.3cm}}
\end{minipage}

\vfill
\begin{center}\bfseries Москва, 2026\end{center}
\end{titlepage}
\setcounter{page}{2}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()
    S = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    doc = TexDoc()
    content.write(doc, S, RES, FIG)

    IMG.mkdir(parents=True, exist_ok=True)
    for name, src in doc.images.items():
        shutil.copyfile(src, IMG / name)
    if not (IMG / "logo.jpeg").exists():
        raise SystemExit("нет img/logo.jpeg — логотип из шаблона (word/media/image1.jpeg)")

    tex = (PREAMBLE + title_page(content.TOPIC)
           + "\n" + r"\renewcommand{\contentsname}{Содержание}" + "\n"
           + r"{\setstretch{1}\tableofcontents}" + "\n"  # содержание — одинарным интервалом + 5 pt, как в образце
           + "".join(doc.parts) + "\n" + r"\end{document}" + "\n")
    (OUT_DIR / "main.tex").write_text(tex, encoding="utf-8")
    print("main.tex:", OUT_DIR / "main.tex", "| рисунков:", doc.fig_n, "| таблиц:", doc.tab_n)

    if args.no_compile:
        return
    miktex = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64" / "xelatex.exe"
    xelatex = shutil.which("xelatex") or (str(miktex) if miktex.exists() else None)
    if not xelatex:
        print("XeLaTeX не найден — main.tex готов, скомпилируйте в Overleaf (компилятор XeLaTeX)")
        return
    for _ in range(2):
        r = subprocess.run([xelatex, "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=OUT_DIR,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            print(r.stdout[-3000:])
            raise SystemExit("ошибка компиляции, см. latex/main.log")
    print("PDF:", OUT_DIR / "main.pdf")


if __name__ == "__main__":
    main()
