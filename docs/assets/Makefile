PDFLATEX ?= pdflatex
PDFTOPPM ?= pdftoppm
PLANTUML ?= plantuml
DPI ?= 300

TEX := $(wildcard *.tex)
PUML := $(wildcard *.puml)
PNGS := $(sort $(TEX:.tex=.png) $(PUML:.puml=.png))
PDFS := $(PNGS:%.png=.build/%.pdf)

.PHONY: all png pdf clean help check-dpi
.DELETE_ON_ERROR:

all: png
png: $(PNGS)
pdf: $(PDFS)

help:
	@echo 'make [png] [DPI=300]        Build all PNGs next to their sources'
	@echo 'make NAME.png [DPI=300]     Build one PNG'
	@echo 'make pdf                    Build all PDFs in .build/'
	@echo 'make .build/NAME.pdf        Build one PDF'
	@echo 'make clean                  Remove build files and PDFs, keeping PNGs'

.build:
	mkdir -p "$@"

.build/%.pdf: %.tex Makefile | .build
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error -output-directory=.build "$<"

.build/%.pdf: %.puml Makefile | .build
	PLANTUML_LIMIT_SIZE=8192 $(PLANTUML) -failfast2 -tpdf -o .build "$<"

# Record the DPI only after rendering. Stamp names also work for rapid
# changes on systems where make compares timestamps to the nearest second.
DPI_STAMPS := $(wildcard .build/*.dpi-$(DPI))
AT_DPI := $(DPI_STAMPS:.build/%.dpi-$(DPI)=%.png)
record_dpi = $(RM) .build/$*.dpi-* && touch ".build/$*.dpi-$(DPI)"

$(TEX:.tex=.png): %.png: .build/%.pdf
	$(PDFTOPPM) -r $(DPI) -singlefile -png "$<" "$*"
	@$(record_dpi)

$(PUML:.puml=.png): %.png: %.puml Makefile | .build
	PLANTUML_LIMIT_SIZE=8192 $(PLANTUML) -failfast2 -tpng -Sdpi=$(DPI) "$<"
	@$(record_dpi)

$(filter-out $(AT_DPI),$(PNGS)): check-dpi
check-dpi:
	@case "$(DPI)" in ''|0*|*[!0-9]*) echo 'DPI must be a positive integer' >&2; exit 1;; esac

clean:
	$(RM) $(PDFS) $(TEX:%.tex=.build/%.aux) $(TEX:%.tex=.build/%.log) .build/*.dpi-*
