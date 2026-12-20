# make all          run every case + post-processing (needs OpenFOAM in PATH)
# make p01          P1 inviscid cylinder: run grid study, post-process
# make p01-post     post-process existing runs only (no OpenFOAM needed)
# make p19          P19 porous channel (injection/suction)
# make p15          P15 Stokes' first problem (and p15-post)
# make p20          P20/P23/P24 laminar flat plate, Re sweep + grid study (and p20-post)
# make docker       build the image;  make lab  start Jupyter in it
# make clean        remove case run directories (keeps results/)
PY      ?= python3
IMAGE   ?= openfoam-viscous-flow:v2412
PROBLEMS = p01 p15 p19 p20

.PHONY: all clean docker lab $(PROBLEMS) $(addsuffix -post,$(PROBLEMS))

all: $(PROBLEMS)

p01:
	cases/p01_cylinder/Allrun
	$(MAKE) p01-post

p01-post:
	$(PY) post/p01_post.py

p19:
	cases/p19_porous_channel/Allrun
	$(MAKE) p19-post

p19-post:
	$(PY) post/p19_post.py
p15:
	cases/p15_stokes_first/Allrun
	$(MAKE) p15-post

p15-post:
	$(PY) post/p15_post.py

p20:
	cases/p20_flat_plate/Allrun
	$(MAKE) p20-post

p20-post:
	$(PY) post/p20_post.py

docker:
	docker build -t $(IMAGE) .

lab:
	docker run --rm -it -p 8888:8888 -v "$(CURDIR)":/work $(IMAGE)

clean:
	for c in cases/*/Allclean; do $$c; done
