# Building the paper

From this directory, run `python3 build_report.py` with Python 3 and Tectonic 0.17.0 on the command path. The script reads the checkpoints and memory samples in `paper-data.json`, writes the vector figures to `elixir-figures.tex`, and compiles `elixir-warehouse-benchmark.tex`. The PDF appears in the same directory. Tectonic resolves the LaTeX packages and fonts on the first build.

The published edition uses Tectonic's default v33 bundle, Latin Modern 2.005 and a fixed build timestamp. With the bundle already cached, run `python3 build_report.py --only-cached`. A partial cache can be supplemented with `--tex-resources DIRECTORY`, where DIRECTORY contains the Latin Modern TeX and Type 1 font resources. The option `--bundle PATH` selects a local Tectonic bundle. Check the PDF against the entry for `paper/elixir-warehouse-benchmark.pdf` in the repository's SHA256SUMS.

The checked-in figure source also allows the article to be compiled directly with a LaTeX installation that includes Latin Modern, geometry, xcolor and hyperref. Run LaTeX until the contents and cross-references settle. Different engines can produce different PDF bytes.
