# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

import os
import torch
import sys
import argparse
import re
from pathlib import Path

BENCHMARK_PROMPTS = [
    # --- DIMENSIÓN 1: GEOMETRÍA SAGRADA Y ESTRUCTURA RÍGIDA ---
    {"id": 1, "dimension": "Geometry_HighFreq", "prompt": "A highly detailed paradox, a floating hyper-orb in a glowing forge, complex sacred geometry, 8k"},
    {"id": 2, "dimension": "Geometry_HighFreq", "prompt": "An intricate infinite Mandelbrot fractal carved out of polished white marble, perfect symmetry, raytracing, ultra-detailed, 8k"},
    {"id": 3, "dimension": "Geometry_HighFreq", "prompt": "Close-up photograph of an antique parquet floor, interlocking herringbone patterned oak wood blocks, deep grain textures, weathered varnish, fine dust in joints, warm side lighting"},
    {"id": 4, "dimension": "Geometry_HighFreq", "prompt": "An isometric transparent glass cube containing a miniature floating castle, sharp edges, internal reflections, light refraction, photorealistic, 4k"},
    {"id": 22, "dimension": "Geometry_HighFreq", "prompt": "A close-up photograph of an ancient mosaic floor, thousands of tiny uneven hand-cut stone tiles, weathered textures, cracked mortar lines, high contrast overhead lighting"},
    {"id": 23, "dimension": "Geometry_HighFreq", "prompt": "A macro shot of a complex spiderweb covered in microscopic dew drops, back-lit by a sharp morning sun, dark forest background, flawless focus on the web structure"},
    {"id": 24, "dimension": "Geometry_HighFreq", "prompt": "Close-up of a semiconductor microchip die, flawless silicon pathways, golden nano-interconnects, repeating grid pattern, micro-photography, 8k"},
    {"id": 25, "dimension": "Geometry_HighFreq", "prompt": "A macro photograph of a gothic cathedral rose window from the inside, thousands of tiny interlocking colorful glass pieces, deep black lead frames, dust motes in the sunbeams"},
    {"id": 26, "dimension": "Geometry_HighFreq", "prompt": "A macro photograph of a vintage camera lens skeleton, an array of overlapping iris blades, brushed steel textures, oil stains on the metal, micro-screws, sharp focus"},
    {"id": 27, "dimension": "Geometry_HighFreq", "prompt": "Close-up of a rustic stone wall, irregular rough blocks of limestone, weathered by centuries of rain, deep textures, harsh shadows cutting through the joints"},
    {"id": 28, "dimension": "Geometry_HighFreq", "prompt": "An array of perfectly aligned parabolic satellite dishes pointing at the stars, sleek metallic mesh texture, crisp clean focus, 4k"},
    {"id": 29, "dimension": "Geometry_HighFreq", "prompt": "A macro shot of dragon scale armor made of layered blackened steel and dark carbon fiber, razor-thin gaps, hand-forged texture, cinematic rim lighting"},
    {"id": 30, "dimension": "Geometry_HighFreq", "prompt": "Top-down schematic of an intricate labyrinth, perfect right angles, crisp high-contrast black and white lines, fine engraving style"},
    {"id": 31, "dimension": "Geometry_HighFreq", "prompt": "Extreme close-up of coarse burlap fabric weave, individual thick jute threads, rough organic texture, raw lighting, hyper-defined fiber strands"},
    {"id": 32, "dimension": "Geometry_HighFreq", "prompt": "A detailed photograph of heavy iron chains covered in thick, bubbly red rust, hanging over an old wooden dock with deep splinters and sea salt crust"},
    {"id": 33, "dimension": "Geometry_HighFreq", "prompt": "A floating hypercubic tesseract in a vacuum chamber, glowing plasma filaments mapping the edges, sharp vector geometry, photorealistic"},
    {"id": 34, "dimension": "Geometry_HighFreq", "prompt": "A macro photograph of an antique printing press type-set tray, hundreds of reversed lead letters, ink stains, worn metallic textures, high-density grain"},
    {"id": 35, "dimension": "Geometry_HighFreq", "prompt": "A macro shot of a weathered ship's hull, layers of peeling turquoise paint revealing rusted iron plates and encrusted barnacles, high tactile fidelity"},
    {"id": 36, "dimension": "Geometry_HighFreq", "prompt": "A crystalline bismuth cluster, perfect step-like geometric concentric squares, iridescent metallic rainbow oxidation, hyper-detailed, 8k"},
    {"id": 37, "dimension": "Geometry_HighFreq", "prompt": "Cinematic portrait of an old blacksmith, intense fiery glow from the forge illuminating his sweat-sheened face, every deep wrinkle and soot mark visible, ultra-realistic"},

    # --- DIMENSIÓN 2: RETRATOS, ANATOMÍA Y RANGOS DINÁMICOS ---
    {"id": 5, "dimension": "Anatomy_Outliers", "prompt": "Cinematic portrait of an ancient cyborg warrior woman, neon reflections on wet skin, ultra-realistic, 85mm lens, 8k"},
    {"id": 6, "dimension": "Anatomy_Outliers", "prompt": "Close-up portrait of an old wrinkled fisherman, dramatic Caravaggio chiaroscuro lighting, every pore, leather skin and white beard hair visible, 85mm, ultra-realistic"},
    {"id": 7, "dimension": "Anatomy_Outliers", "prompt": "A ballerina dancing in a violent splash of colorful neon water, high speed photography, highly dynamic pose, dark atmosphere, masterpiece"},
    {"id": 8, "dimension": "Anatomy_Outliers", "prompt": "Close-up portrait of a coal miner, face covered in thick black soot and grit, sweat cutting clean lines down his cheeks, piercing intense eyes, raw grainy texture, 35mm lens"},
    {"id": 38, "dimension": "Anatomy_Outliers", "prompt": "Close-up of a vintage hand-woven tapestry, coarse woolen threads, intricate historical scene with fading mineral pigments, heavy fabric texture under raking light"},
    {"id": 39, "dimension": "Anatomy_Outliers", "prompt": "Portrait of a retro aviator, weathered brown leather jacket, sheepskin collar with coarse wool fibers, dusty brass goggles, film grain, cinematic lighting"},
    {"id": 40, "dimension": "Anatomy_Outliers", "prompt": "A gritty macro shot of dried, cracked desert mud flats, deep polygonal fissures, rough earthy texture, hot blinding overhead sunlight, high contrast"},
    {"id": 41, "dimension": "Anatomy_Outliers", "prompt": "Cinematic side-profile of an athletic runner mid-stride, hyper-defined muscle fibers, visible tension, exploding sweat particles, sharp motion blur"},
    {"id": 42, "dimension": "Anatomy_Outliers", "prompt": "Close-up photograph of old copper sheets on a roof, intense green verdigris patina, flaking metal scales, rivets, high tactile texture, natural overcast light"},
    {"id": 43, "dimension": "Anatomy_Outliers", "prompt": "Gritty macro of a weathered leather saddle, deep cracks in the hide, coarse hand-stitching, dark oil stains, warm dusty stable lighting"},
    {"id": 44, "dimension": "Anatomy_Outliers", "prompt": "A close-up photograph of an ancient stone sarcophagus, deeply carved hieroglyphs covered in centuries of fine dust, rough granite grain, low-key dramatic shadows"},
    {"id": 45, "dimension": "Anatomy_Outliers", "prompt": "Extreme macro of a tiger's snout and whiskers, individual coarse fur hairs, wet nose texture, raw natural lighting, hyper-realistic masterpiece"},
    {"id": 46, "dimension": "Anatomy_Outliers", "prompt": "A dancer frozen in mid-air, back-lit by a single powerful spotlight, dense dust atmosphere, high-definition skin pores, muscle striations visible"},
    {"id": 47, "dimension": "Anatomy_Outliers", "prompt": "Close-up of a classical marble statue coming to life, fine cracks splitting to reveal human skin underneath, bleeding gold light, ultra-detailed"},
    {"id": 48, "dimension": "Anatomy_Outliers", "prompt": "Macro shot of a rough chunk of charcoal, glistening silver-black fractured facets, fine carbon dust, high-contrast side lighting highlighting the brittle texture"},
    {"id": 49, "dimension": "Anatomy_Outliers", "prompt": "Macro photography of an old watchmaker's face, magnifying loupe attached to his eye, crisp iris details, mechanical reflections, 8k"},
    {"id": 50, "dimension": "Anatomy_Outliers", "prompt": "A dramatic close-up portrait of an astronaut looking at a nuclear blast, explosion reflection inside the gold helmet visor, ultra-realistic skin"},
    {"id": 51, "dimension": "Anatomy_Outliers", "prompt": "Gritty close-up portrait of a field worker during harvest, dust and dirt mixed with sweat on his brow, straw fibers in his hair, deep golden hour rim lighting"},
    {"id": 52, "dimension": "Anatomy_Outliers", "prompt": "A detailed photograph of a weathered wooden door, peeling dark red paint revealing deep grey splinters and rough knots, heavy hand-forged iron hinges, dramatic lighting"},
    {"id": 53, "dimension": "Anatomy_Outliers", "prompt": "Extreme close-up portrait of an old indigenous shaman, traditional complex facial paint with fine mud cracks, piercing eyes, ultra-high fidelity"},

    # --- DIMENSIÓN 3: PAISAJES, ATMÓSFERA E ILUMINACIÓN VOLUMÉTRICA ---
    {"id": 9, "dimension": "Atmosphere_BiasShift", "prompt": "A cinematic shot of an ancient stone bridge over a roaring river, rough moss-covered granite blocks, heavy textures, morning mist, dramatic low-key lighting"},
    {"id": 10, "dimension": "Atmosphere_BiasShift", "prompt": "Gothic cathedral interior lit by moonlight, volumetric fog, dramatic shadows, symmetrical, photorealistic"},
    {"id": 11, "dimension": "Atmosphere_BiasShift", "prompt": "A misty pine forest at sunrise, dramatic god rays cutting through the dense volumetric fog, morning dew, soft pastel color gradients, cinematic atmosphere"},
    {"id": 12, "dimension": "Atmosphere_BiasShift", "prompt": "An old dusty library with thousands of books, sunbeams illuminating millions of floating dust motes, warm vintage color grading, photorealistic"},
    {"id": 54, "dimension": "Atmosphere_BiasShift", "prompt": "Cinematic shot of a steam locomotive charging through a dark canyon, massive billowing plumes of thick black smoke and white steam illuminated by firebox glow, grit and ash in the air"},
    {"id": 55, "dimension": "Atmosphere_BiasShift", "prompt": "An erupting volcano at midnight, deep crimson lava flows cutting through thick black smoke, dense ash cloud lit by blue volcanic lightning"},
    {"id": 56, "dimension": "Atmosphere_BiasShift", "prompt": "Deep underwater abyss, sunbeams piercing the ocean surface creating long god rays, tiny glowing plankton particles, massive whale shadow, 8k"},
    {"id": 57, "dimension": "Atmosphere_BiasShift", "prompt": "A cyberpunk alleyway at 3 AM, dense heavy rain, neon pink and turquoise signs bleeding into thick volumetric smog, wet ground reflections"},
    {"id": 58, "dimension": "Atmosphere_BiasShift", "prompt": "A gritty cinematic view of a stormy medieval battlefield after the rain, deep muddy puddles reflecting a dark grey sky, scattered wooden fragments and iron chainmail textures in the muck"},
    {"id": 59, "dimension": "Atmosphere_BiasShift", "prompt": "A massive futuristic greenhouse containing a bioluminescent rainforest, glass roof covered in rain droplets, soft internal vapor fog, cinematic"},
    {"id": 60, "dimension": "Atmosphere_BiasShift", "prompt": "Steaming natural hot springs in a snowy mountain peak at dusk, thick white sulfur steam mixing with cold blue atmosphere, hyper-realistic"},
    {"id": 61, "dimension": "Atmosphere_BiasShift", "prompt": "A dark oil painting of a lonely lighthouse amidst massive turbulent sea waves, thick textured impasto paint layers, visible heavy brushstrokes, somber moody tones"},
    {"id": 62, "dimension": "Atmosphere_BiasShift", "prompt": "An abandoned industrial warehouse, roof windows broken, massive shafts of golden morning light creating heavy volumetric fog and shadow contrast"},
    {"id": 63, "dimension": "Atmosphere_BiasShift", "prompt": "A cinematic moody shot of a dense swamp at midnight, gnarled ancient trees wrapped in thick hanging Spanish moss, a heavy blanket of low-lying green fog over the dark water"},
    {"id": 64, "dimension": "Atmosphere_BiasShift", "prompt": "A server room colaspsed in frost, glowing cyan status lights diffusing through layers of thick ice and sharp crystalline icicles"},
    {"id": 65, "dimension": "Atmosphere_BiasShift", "prompt": "A dramatic storm cell forming over a midwestern wheat field, churning green and dark purple clouds, epic scale, low horizon lighting"},
    {"id": 66, "dimension": "Atmosphere_BiasShift", "prompt": "A massive geothermal vents field, boiling mud pots, heavy steam clouds backlit by a deep orange and amber setting sun, cinematic"},
    {"id": 67, "dimension": "Atmosphere_BiasShift", "prompt": "A lone lighthouse on a jagged cliff during a category 5 hurricane, massive white sea foam waves exploding against rocks, dark chaotic atmosphere"},
    {"id": 68, "dimension": "Atmosphere_BiasShift", "prompt": "A desolate arctic research station at midnight during the aurora borealis, green and violet light painting the heavy snow drifts, deep cold atmosphere"},
    {"id": 69, "dimension": "Atmosphere_BiasShift", "prompt": "An ancient zen stone garden shrouded in thick morning fog, dew drops on moss, single beam of light hitting the central stone, macro detail"},

    # --- DIMENSIÓN 4: ESTILOS NO FOTORREALISTAS Y TEXTURAS ---
    {"id": 13, "dimension": "Artistic_KDrift", "prompt": "Anime style illustration of a cyberpunk city street in the rain, vibrant colors, Studio Ghibli style, 4k"},
    {"id": 14, "dimension": "Artistic_KDrift", "prompt": "Thick impasto oil painting of a stormy ocean, heavy brushstrokes, vibrant dramatic colors, masterpiece"},
    {"id": 15, "dimension": "Artistic_KDrift", "prompt": "A detailed charcoal sketch of a roaring lion, heavy textured paper, crosshatching technique, expressive smudges, high contrast, masterpiece"},
    {"id": 16, "dimension": "Artistic_KDrift", "prompt": "A vibrant watercolor painting of a Parisian cafe, color bleeding, wet-on-wet technique, elegant artistic splatters, high quality"},
    {"id": 70, "dimension": "Artistic_KDrift", "prompt": "A gritty charcoal portrait of an old miner, rough expressive crosshatching, dark smudges of carbon dust on textured fine art paper, raw emotion, high contrast"},
    {"id": 71, "dimension": "Artistic_KDrift", "prompt": "Intricate stained glass window depicting a cosmic supernova explosion, vibrant deep colors, heavy lead lines, light passing through, 8k"},
    {"id": 72, "dimension": "Artistic_KDrift", "prompt": "Traditional Japanese ukiyo-e woodblock print of a mecha robot fighting a sea dragon in giant waves, textured paper grain, vintage colors"},
    {"id": 73, "dimension": "Artistic_KDrift", "prompt": "A renaissance fresco painting on a crumbling stone wall, cracked plaster texture, faded pigments, exposing old brick layers underneath"},
    {"id": 74, "dimension": "Artistic_KDrift", "prompt": "A high-contrast linocut print of a dark dense pine forest, rugged raw hand-carved textures, solid black ink against textured cream paper"},
    {"id": 75, "dimension": "Artistic_KDrift", "prompt": "A dark gothic dark ambient album cover illustration, scratchy ink linework, cross-hatching, surreal horror elements, textured paper"},
    {"id": 76, "dimension": "Artistic_KDrift", "prompt": "Vibrant oil pastel portrait of a crying man, thick heavy color layering, visible oil crayon textures, expressive color bleeding, masterpiece"},
    {"id": 77, "dimension": "Artistic_KDrift", "prompt": "An intricate ancient Egyptian papyrus painting, organic fiber textures and vertical reed lines visible in the paper, detailed hieroglyphs drawn in rough black mineral ink, accents of real flaking gold leaf, weathered antique look"},
    {"id": 78, "dimension": "Artistic_KDrift", "prompt": "Abstract Expressionist action painting, massive splatters of liquid gold and matte crimson, thick texture layers, Jackson Pollock style"},
    {"id": 79, "dimension": "Artistic_KDrift", "prompt": "A classic pop art comic book panel, heavy halftone dot patterns, solid bold black ink lines, flat primary colors, high contrast"},
    {"id": 80, "dimension": "Artistic_KDrift", "prompt": "An expressive gouache painting of a dense chaotic marketplace, dry brush strokes, visible opaque paint layers, textured watercolor paper"},
    {"id": 81, "dimension": "Artistic_KDrift", "prompt": "A rustic woodcut print of an ancient forge, rough chiseled ink textures, heavy primitive lines, raw high contrast black and white"},
    {"id": 82, "dimension": "Artistic_KDrift", "prompt": "An elaborate mosaic art piece made of thousands of fragmentized glazed ceramic shards, color bleeding grout lines, macro clay textures"},
    {"id": 83, "dimension": "Artistic_KDrift", "prompt": "A gritty, close-up photograph of a vintage leather-bound ledger from the 1800s, water stains, mold spots, handwritten calligraphy in iron gall ink that has faded to a dark brown, raw texture"},
    {"id": 84, "dimension": "Artistic_KDrift", "prompt": "An extreme macro photograph of coarse sea salt crystals, irregular rough translucent facets, tiny impurities trapped inside, resting on a dark slate plate with heavy texture"},
    {"id": 85, "dimension": "Artistic_KDrift", "prompt": "Macro shot of a heavily used pottery wheel, thick layers of dried caked grey clay with deep circular grooves, coarse earthy slip textures, natural lighting"},

    # --- DIMENSIÓN 5: MACROS Y RENDERS COMPLEJOS ---
    {"id": 17, "dimension": "Macro_3DRender", "prompt": "Macro photography of a mechanical insect made of gold and sapphire resting on a leaf, shallow depth of field"},
    {"id": 18, "dimension": "Macro_3DRender", "prompt": "Abstract fluid simulation, mixing metallic gold and matte black paint, 8k resolution, photorealistic"},
    {"id": 19, "dimension": "Macro_3DRender", "prompt": "A cute fluffy red panda wearing steampunk goggles, 3d render, Unreal Engine 5, Pixar style"},
    {"id": 20, "dimension": "Macro_3DRender", "prompt": "An astronaut floating in the ruins of an ancient temple floating in deep space, glowing cosmic dust, 8k"},
    {"id": 86, "dimension": "Macro_3DRender", "prompt": "Macro photography of an old blacksmith's file, cross-cut steel teeth filled with iron shavings and rust particles, high-density industrial texture, sharp focus"},
    {"id": 87, "dimension": "Macro_3DRender", "prompt": "An extreme close-up of a weathered, dried-up piece of driftwood, deep twisting grooves, splintered silver-grey grain, encrusted sand grains, macro lens"},
    {"id": 88, "dimension": "Macro_3DRender", "prompt": "Extreme macro of a record needle riding a vinyl groove, sharp metal tip, micro dust particles under harsh laboratory light, depth of field"},
    {"id": 89, "dimension": "Macro_3DRender", "prompt": "A macro photograph of rusted iron gears, corroded porous metal textures, flaking orange oxidation, deep shadow valleys, hyper-realistic"},
    {"id": 90, "dimension": "Macro_3DRender", "prompt": "Extreme macro photograph of an oxidized copper coin, rugged green encrustations, worn raised lettering, deep pits and metallic texture, raking studio light"},
    {"id": 91, "dimension": "Macro_3DRender", "prompt": "Macro photography of an old jute rope, thick frayed fibers, coarse twisted strands, dust motes trapped in the lint, rough tactical appearance, dark background"},
    {"id": 92, "dimension": "Macro_3DRender", "prompt": "Extreme macro shot of a weathered block of sandstone, layered colored bands of red and yellow grains, rough granular texture, deep micro-crevices"},
    {"id": 93, "dimension": "Macro_3DRender", "prompt": "Macro photograph of a decaying autumn leaf, intricate network of skeletal veins exposed, dew droplets clinging, ultra-high contrast"},
    {"id": 94, "dimension": "Macro_3DRender", "prompt": "Macro photograph of heavy woolen tweed fabric, coarse irregular threads of dark grey and ochre, thick fibrous texture, individual wool strands catching the light"},
    {"id": 95, "dimension": "Macro_3DRender", "prompt": "A miniature cyberpunk diorama built inside a glass lightbulb, tiny glowing neon wires, micro skyscrapers, intricate handcrafted detail, 8k"},
    {"id": 96, "dimension": "Macro_3DRender", "prompt": "A close-up shot of a thick impasto oil painting canvas, massive dried ridges of cerulean blue and titanium white paint, deep cracks from drying, heavy structural shadow"},
    {"id": 97, "dimension": "Macro_3DRender", "prompt": "Extreme macro of a piece of natural volcanic pumice stone, highly porous spongy texture, thousands of microscopic sharp glass cavities, matte charcoal black"},
    {"id": 98, "dimension": "Macro_3DRender", "prompt": "Macro photography of an intricate snowflake melting on a black metallic plate, fine crystal lattice symmetry breaking into water beads"},
    {"id": 99, "dimension": "Macro_3DRender", "prompt": "Macro photography of an antique hand-forged iron key, pitting on the dark metal surface, fine rust dust inside the key notches, high tactile fidelity"},

    # --- PROMPT DE AUTOR: SIGNATURE LAB CORE ---
    {"id": 21, "dimension": "ATHQ_Signature_Core", "prompt": "Cinematic medium shot of a blacksmith working at an anvil, white-hot molten metal spraying sparks, gritty textures of soot and rust, heavy muscles tensed, sweat glistening, dark background, 8k"},
    {"id": 100, "dimension": "ATHQ_Signature_Core", "prompt": "A masterful hyper-detailed macro photography of a metal forge. A physical penteract crystal matrix floating above an open thermite crucible. Molten bfloat16 liquid metal pouring into an ultra-precise XEIRON multi-precision tile mold. Golden micro-circuits and fiber-optic cables emitting neon-blue light, reflecting on polished black titanium panels. High-frequency geometric lines mapping the spatial std distribution across the hardware. Dramatic chiaroscuro lighting, volcanic embers floating, 8k resolution, photorealistic masterpiece."}
]

def generate_slug(text, max_len=15):
    """Genera un slug limpio y compacto a partir del prompt."""
    slug = text.lower()
    slug = re.sub(r'[^a-z0-9\s_]', '', slug)
    slug = re.sub(r'[\s_]+', '_', slug).strip('_')
    words = [w for w in slug.split('_') if w not in ['a', 'an', 'the', 'style', 'cinematic']]
    clean_slug = "_".join(words)
    return clean_slug[:max_len].strip('_')

def get_prompts_by_tier(tier="deep"):
    """Filtra los prompts según el nivel de ejecución requerido."""
    if tier == "fast":
        return [p for p in BENCHMARK_PROMPTS if p["id"] in [1, 5, 13, 21]]
    return BENCHMARK_PROMPTS

def precompute():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--tier", type=str, choices=["fast", "deep"], default="deep")
    parser.add_argument("--te-path", type=str, default=None, help="Ruta a un directorio, archivo de pesos (.safetensors/.pt) o ID de HF para el Text Encoder")
    parser.add_argument("--prompts-file", type=str, default=None, help="Ruta a un archivo .txt o .json con prompts externos")
    parser.add_argument("--model-arch", type=str, choices=["z_image", "sefi", "krea"], default=None,
                         help="Arquitectura del modelo (evita que el fallback de carga asuma siempre "
                              "ZImagePipeline si DiffusionPipeline.from_pretrained falla; mismo flag que "
                              "batch_tribunal.py, se recomienda fijarlo siempre)")
    parser.add_argument("--negative-prompt", type=str, default=None,
                         help="Prompt negativo para CFG (solo z_image). Por defecto el vacio, que es lo que codifica diffusers. "
                              "Se guarda en la clave `negative_prompt_embeds` (mismo para todos los prompts del lote)")
    parser.add_argument("--max-sequence-length", type=int, default=None,
                         help="Longitud maxima de secuencia de tokens para el text encoder (ej: 256 o 512)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f" 🧠 PRE-COMPUTANDO EMBEDDINGS (TIER: {args.tier.upper()})")
    print("=" * 70)

    if args.prompts_file:
        p_path = Path(args.prompts_file)
        if not p_path.exists():
            print(f"[ERROR] Archivo de prompts no encontrado: {args.prompts_file}")
            sys.exit(1)
            
        if p_path.suffix.lower() == '.json':
            import json
            with open(p_path, 'r', encoding='utf-8') as f:
                prompts_to_run = json.load(f)
        else:
            prompts_to_run = []
            with open(p_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and not line.startswith("//"):
                        prompts_to_run.append({"id": len(prompts_to_run) + 1, "dimension": "Custom", "prompt": line})
        print(f"[INFO] Cargados {len(prompts_to_run)} prompts desde {args.prompts_file}")
    else:
        prompts_to_run = get_prompts_by_tier(args.tier)

    # Verificamos si ya existen todos
    all_exist = True
    for item in prompts_to_run:
        slug_str = generate_slug(item["prompt"])
        filename = f"prompt_{item['id']:03d}_{slug_str}_embeds.pt"
        if not (out_dir / filename).exists():
            all_exist = False
            break
            
    if all_exist:
        print("[OK] Todos los embeddings ya están cacheados en disco. Saltando...")
        return

    from diffusers import DiffusionPipeline

    print(f"Cargando pipeline base desde: {args.model_dir}")

    kwargs_pipe = {
        "transformer": None,
        "vae": None,
        "trust_remote_code": False,
    }

    custom_te_file = None
    text_encoder = None
    tokenizer = None
    if args.te_path:
        te_p = Path(args.te_path)
        if te_p.is_file():
            custom_te_file = te_p
        else:
            print(f"  -> Usando Text Encoder personalizado desde directorio/HF: {args.te_path}")
            from transformers import AutoModel, AutoTokenizer
            text_encoder = AutoModel.from_pretrained(args.te_path, torch_dtype=torch.bfloat16)
            tokenizer = AutoTokenizer.from_pretrained(args.te_path)
            
    try:
        pipe = DiffusionPipeline.from_pretrained(args.model_dir, **kwargs_pipe)
    except Exception as e:
        print(f"  [WARN] Falló la carga automática ({e}). Activando modo de bifurcación directo (Bypass de index)...")
        # OJO: no asumir siempre ZImagePipeline aqui -- para SeFi/Krea (arquitectura Flux2)
        # hay que usar FluxZImagePipeline. transformer/vae siempre son None en este script
        # (solo se precomputan embeddings de texto), asi que la unica diferencia real es la
        # clase, pero conviene ser explicito via --model-arch en vez de adivinar.
        if getattr(args, "model_arch", None) in ("sefi", "krea"):
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
            from flux_z_image_pipeline import FluxZImagePipeline
            pipe = FluxZImagePipeline(
                scheduler=None,
                vae=None,
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                transformer=None
            )
        else:
            from diffusers import ZImagePipeline
            pipe = ZImagePipeline(
                scheduler=None,
                vae=None,
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                transformer=None
            )
    
    if text_encoder is not None:
        pipe.text_encoder = text_encoder
    if tokenizer is not None:
        pipe.tokenizer = tokenizer
    
    if custom_te_file is not None:
        print(f"  -> Cargando pesos de Text Encoder personalizados desde archivo único: {custom_te_file.name}")
        if custom_te_file.suffix == ".gguf":
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from load_gguf import load_gguf_model, qwen3_gguf_key_map
            state_dict = load_gguf_model(str(custom_te_file), prefix_mapping=qwen3_gguf_key_map)
        elif custom_te_file.suffix == ".safetensors":
            from safetensors.torch import load_file
            state_dict_raw = load_file(str(custom_te_file))
            state_dict = {}
            for k, v in state_dict_raw.items():
                if k.startswith("model."):
                    state_dict[k[len("model."):]] = v
                else:
                    state_dict[k] = v
        else:
            state_dict = torch.load(str(custom_te_file), map_location="cpu", weights_only=True)

        if hasattr(pipe, "text_encoder") and pipe.text_encoder is not None:
            result = pipe.text_encoder.load_state_dict(state_dict, strict=False)
            n_loaded = len(state_dict) - len(result.unexpected_keys)
            print(f"     [OK] Pesos del Text Encoder inyectados: {n_loaded}/{len(state_dict)} claves reconocidas.")
            if result.missing_keys:
                print(f"     [WARN] {len(result.missing_keys)} claves del modelo sin peso asignado "
                      f"(ej: {result.missing_keys[:3]})")
            if result.unexpected_keys:
                print(f"     [WARN] {len(result.unexpected_keys)} claves del archivo no reconocidas "
                      f"por el modelo (ej: {result.unexpected_keys[:3]})")
        else:
            print("     [WARN] El pipeline no tiene un componente 'text_encoder' activo para inyectar pesos.")
    
    if hasattr(pipe, 'transformer'):
        del pipe.transformer
    if hasattr(pipe, 'vae'):
        del pipe.vae
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    
    pipe = pipe.to("cuda")

    for i, item in enumerate(prompts_to_run):
        print(f"Codificando prompt [{i+1}/{len(prompts_to_run)}] (ID:{item['id']}): {item['prompt'][:50]}...")
        # Sin no_grad(), cada llamada construye y RETIENE el grafo de autograd
        # completo (activaciones de las 36 capas del text encoder) — esto
        # explica tanto el pico de VRAM alto como el crecimiento continuo a
        # lo largo del bucle (ninguna activación se liberaba entre prompts).
        kwargs_encode = {"prompt": item["prompt"]}
        if getattr(args, "max_sequence_length", None) is not None:
            kwargs_encode["max_sequence_length"] = args.max_sequence_length

        # Krea2: encode_prompt no acepta negativo (el pipeline lo codifica aparte con su propia mascara): se codifica en una segunda
        # llamada y se guarda como negative_prompt_embeds + negative_prompt_embeds_mask (CFG del Krea-2-Raw).
        neg_krea = None
        if getattr(args, "negative_prompt", None) is not None:
            if getattr(args, "model_arch", None) == "krea":
                kw_neg = {k: v for k, v in kwargs_encode.items() if k != "prompt"}
                with torch.no_grad():
                    neg_krea = pipe.encode_prompt(prompt=args.negative_prompt, **kw_neg)
            else:
                kwargs_encode["negative_prompt"] = args.negative_prompt

        with torch.no_grad():
            res = pipe.encode_prompt(**kwargs_encode)

        prompt_embeds = None
        pooled_embeds = None
        prompt_embeds_mask = None

        if isinstance(res, (tuple, list)):
            prompt_embeds = res[0]
            if len(res) == 2:
                prompt_embeds_mask = res[1]
            elif len(res) >= 3:
                pooled_embeds = res[2]
        else:
            prompt_embeds = res

        if isinstance(prompt_embeds, list):
            prompt_embeds = prompt_embeds[0]
        if isinstance(pooled_embeds, list):
            pooled_embeds = pooled_embeds[0]
        if isinstance(prompt_embeds_mask, list):
            prompt_embeds_mask = prompt_embeds_mask[0]
            
        data = {
            "prompt_embeds": prompt_embeds.cpu() if torch.is_tensor(prompt_embeds) else prompt_embeds,
        }
        # Z-Image: encode_prompt devuelve (positivo, negativo) y la rama `len(res) == 2` de arriba guardaba el NEGATIVO bajo la clave
        # `prompt_embeds_mask` (nombre engañoso: no es una mascara). Se conserva por compatibilidad con los .pt ya generados y se anade
        # la clave explicita `negative_prompt_embeds`, que es la que usa el motor de inferencia para el CFG.
        if (torch.is_tensor(prompt_embeds_mask) and prompt_embeds_mask.ndim == 2 and torch.is_tensor(prompt_embeds)
                and prompt_embeds_mask.shape[-1] == prompt_embeds.shape[-1]):
            data["negative_prompt_embeds"] = prompt_embeds_mask.cpu()
        if pooled_embeds is not None:
            data["pooled_prompt_embeds"] = pooled_embeds.cpu() if torch.is_tensor(pooled_embeds) else pooled_embeds
        if prompt_embeds_mask is not None:
            data["prompt_embeds_mask"] = prompt_embeds_mask.cpu() if torch.is_tensor(prompt_embeds_mask) else prompt_embeds_mask
        if neg_krea is not None:
            data["negative_prompt_embeds"] = neg_krea[0].cpu()        # misma forma que el positivo (con eje de lote)
            data["negative_prompt_embeds_mask"] = neg_krea[1].cpu()

        slug_str = generate_slug(item["prompt"])
        filename = f"prompt_{item['id']:03d}_{slug_str}_embeds.pt"
        torch.save(data, out_dir / filename)

        del res, prompt_embeds, pooled_embeds, prompt_embeds_mask, data
        torch.cuda.empty_cache()

    print(f"[OK] Embeddings guardados en: {out_dir}")

if __name__ == "__main__":
    precompute()
