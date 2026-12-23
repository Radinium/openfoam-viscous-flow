# make all          run every case + post-processing (needs OpenFOAM in PATH)
# make p01          P1 inviscid cylinder: run grid study, post-process
# make p01-post     post-process existing runs only (no OpenFOAM needed)
# make p19          P19 porous channel (injection/suction)
# make p33          P33 power-law Poiseuille/Couette
# make p15          P15 Stokes' first problem (and p15-post)
# make p11          P11 Couette viscous heating (and p11-post)
# make p21          P21 Blasius flat plate (and p21-post)
# make p22          P22 Falkner-Skan wedge flows (and p22-post)
# make p14          P14 Hiemenz stagnation-point flow (and p14-post)
# make p16          P16 stagnation-point heat transfer (and p16-post)
# make p13          P13 (and p13-post)
# make p09          P09 (and p09-post)
# make p12          P12 rotating cylinders + Taylor vortices (and p12-post)
# make p10          P10 (and p10-post)
# make p17          P17 Stokes' second problem (oscillating plate) (and p17-post)
# make p41          P41 thermal boundary layer, Pohlhausen (and p41-post)
# make p35          P35 laminar plane jet and wake (and p35-post)
# make p20          P20/P23/P24 laminar flat plate, Re sweep + grid study (and p20-post)
# make p37          P37 belt drag-out film (and p37-post)
# make p08          P08 (and p08-post)
# make p05          P5 inclined film (and p05-post)
# make p36          P36 von Karman rotating disk (and p36-post)
# make p18          P18 asymptotic suction profile (and p18-post)
# make p38          P38 porous cylinder radial flow (and p38-post)
# make p39          P39 slider bearing, Reynolds lubrication (and p39-post)
# make docker       build the image;  make lab  start Jupyter in it
# make clean        remove case run directories (keeps results/)
PY      ?= python3
IMAGE   ?= openfoam-viscous-flow:v2412
PROBLEMS = p01 p05 p08 p09 p10 p11 p12 p13 p14 p15 p16 p17 p18 p19 p20 p21 p22 p27 p31 p32 p33 p35 p36 p37 p38 p39 p41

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

p11:
	cases/p11_couette_heating/Allrun
	cases/p11_couette_heating/Allrun sweep
	$(MAKE) p11-post

p11-post:
	$(PY) post/p11_post.py

p21:
	cases/p21_blasius/Allrun
	DOM=2 cases/p21_blasius/Allrun 100000:200
	$(MAKE) p21-post

p21-post:
	$(PY) post/p21_post.py

p22:
	cases/p22_falkner_skan/Allrun
	$(MAKE) p22-post
p22-post:
	$(PY) post/p22_post.py
p14:
	cases/p14_hiemenz/Allrun
	$(MAKE) p14-post
p14-post:
	$(PY) post/p14_post.py
p16:
	cases/p16_stagnation_heat/Allrun
	$(MAKE) p16-post
p16-post:
	$(PY) post/p16_post.py
p13:
	cases/p13_hagen_poiseuille/Allrun
	$(MAKE) p13-post
p13-post:
	$(PY) post/p13_post.py
p09:
	cases/p09_stokes_sphere/Allrun
	$(MAKE) p09-post
p09-post:
	$(PY) post/p09_post.py
p12:
	cases/p12_couette_cylinders/Allrun
	cases/p12_taylor_vortices/Allrun
	$(MAKE) p12-post
p12-post:
	$(PY) post/p12_post.py
p10:
	cases/p10_couette_poiseuille/Allrun
	$(MAKE) p10-post
p10-post:
	$(PY) post/p10_post.py
p17:
	cases/p17_stokes_second/Allrun
	cases/p17_stokes_second/Allrun rest
	$(MAKE) p17-post
p17-post:
	$(PY) post/p17_post.py
p41:
	cases/p41_thermal_bl/Allrun
	$(MAKE) p41-post
p41-post:
	$(PY) post/p41_post.py
p35:
	cases/p35_jet/Allrun
	cases/p35_wake/Allrun
	$(MAKE) p35-post
p35-post:
	$(PY) post/p35_post.py
p20:
	cases/p20_flat_plate/Allrun
	$(MAKE) p20-post
p20-post:
	$(PY) post/p20_post.py
p37:
	cases/p37_belt_dragout/Allrun
	$(MAKE) p37-post
p37-post:
	$(PY) post/p37_post.py
p08:
	cases/p08_channel_vorticity/Allrun
	$(MAKE) p08-post
p08-post:
	$(PY) post/p08_post.py
p05:
	cases/p05_inclined_film/Allrun
	$(MAKE) p05-post
p05-post:
	$(PY) post/p05_post.py
p39:
	cases/p39_slider_bearing/Allrun
	$(MAKE) p39-post
p39-post:
	$(PY) post/p39_post.py

p36:
	cases/p36_rotating_disk/Allrun
	$(MAKE) p36-post

p36-post:
	$(PY) post/p36_post.py
p18:
	cases/p18_asymptotic_suction/Allrun
	$(MAKE) p18-post
p18-post:
	$(PY) post/p18_post.py

p38:
	cases/p38_porous_cylinder/Allrun
	$(MAKE) p38-post

p38-post:
	$(PY) post/p38_post.py

docker:
	docker build -t $(IMAGE) .

lab:
	docker run --rm -it -p 8888:8888 -v "$(CURDIR)":/work $(IMAGE)

clean:
	for c in cases/*/Allclean; do $$c; done

p33:
	cd cases/p33_power_law && ./Allrun
	$(MAKE) p33-post

p33-post:
	$(PY) post/p33_post.py
p32:
	cases/p32_triangle_duct/Allrun
	$(MAKE) p32-post
p32-post:
	$(PY) post/p32_post.py
p31:
	cases/p31_annular_couette/Allrun
	$(MAKE) p31-post
p31-post:
	$(PY) post/p31_post.py
p27:
	cases/p27_shear_layer/Allrun
	$(MAKE) p27-post
p27-post:
	$(PY) post/p27_post.py
# P40 momentum integral with transpiration (no OpenFOAM): exact BL solve + page build
p40:
	$(PY) post/p40_post.py
	$(PY) post/p40_build_page.py
