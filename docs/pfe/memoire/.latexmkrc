# latexmk main.tex  → pdflatex + biber ; fichiers auxiliaires dans build/
$pdf_mode = 1;
$out_dir = 'build';
$bibtex_use = 2;
@default_files = ('main.tex');
