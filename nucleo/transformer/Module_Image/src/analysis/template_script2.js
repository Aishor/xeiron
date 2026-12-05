// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
// Licencia comercial: xeiron.forge@gmail.com

        let currentModalBaseImg = "";
        let currentModalModel = "";
        let currentModalPromptObj = null;
        let currentModalPromptIndex = 0;
        let modalZoomScale = 1.0;

        function openSliderModal(model, promptIndex) {
            const p = reportData.prompts[promptIndex];
            currentModalPromptObj = p;
            currentModalPromptIndex = promptIndex;
            currentModalModel = model;
            
            let baseKey = "baseline";
            if (model.toLowerCase().includes("mdl")) {
                if (p.images["baseline-MDL"]) baseKey = "baseline-MDL";
                else if (p.images["baseline-mdl"]) baseKey = "baseline-mdl";
            }
            currentModalBaseImg = p.images[baseKey] || p.images.baseline || "";
            
            document.getElementById("sliderTitle").innerText = `${baseKey.toUpperCase()} vs ${model.toUpperCase()}`;
            
            // Reset zoom scale and styling
            modalZoomScale = 1.0;
            const imgBase = document.getElementById("sliderImgBase");
            const imgTarget = document.getElementById("sliderImgTarget");
            imgBase.src = currentModalBaseImg;
            imgBase.style.transform = "scale(1)";
            imgBase.style.transformOrigin = "center center";
            imgTarget.style.transform = "scale(1)";
            imgTarget.style.transformOrigin = "center center";
            
            setModalViewMode('render');
            
            document.getElementById("sliderModal").style.display = "flex";
            updateSlider(50);
            document.getElementById("sliderInput").value = 50;
        }

        function closeSliderModal() {
            document.getElementById("sliderModal").style.display = "none";
        }

        function updateSlider(val) {
            document.getElementById("sliderOverlay").style.clipPath = `polygon(0 0, ${val}% 0, ${val}% 100%, 0 100%)`;
            document.getElementById("sliderHandle").style.left = `${val}%`;
        }

        function setModalViewMode(mode) {
            const p = currentModalPromptObj;
            const m = currentModalModel;
            
            document.getElementById("modalBtnRender").classList.toggle("active", mode === 'render');
            document.getElementById("modalBtnDiff").classList.toggle("active", mode === 'diff');
            document.getElementById("modalBtnHist").classList.toggle("active", mode === 'hist');
            document.getElementById("modalBtnSobel").classList.toggle("active", mode === 'sobel');
            document.getElementById("modalBtnFFT").classList.toggle("active", mode === 'fft');
            
            let targetSrc = "";
            if (mode === 'diff') targetSrc = p.images_diff[m] || p.images[m];
            else if (mode === 'hist') targetSrc = p.images_diff[m + "_histmap"] || p.images[m];
            else if (mode === 'sobel') targetSrc = p.images_diff[m + "_sobel"] || p.images[m];
            else if (mode === 'fft') targetSrc = p.images_diff[m + "_fft"] || p.images[m];
            else targetSrc = p.images[m] || "";
            
            document.getElementById("sliderImgTarget").src = targetSrc;
        }

        // Eventos de Zoom mediante rueda del ratón y arrastre/posición dentro del Slider Modal
        window.addEventListener('DOMContentLoaded', () => {
            const sliderContainer = document.getElementById("sliderContainer");
            const imgBase = document.getElementById("sliderImgBase");
            const imgTarget = document.getElementById("sliderImgTarget");

            sliderContainer.addEventListener("wheel", e => {
                e.preventDefault();
                const delta = e.deltaY < 0 ? 0.25 : -0.25;
                modalZoomScale = Math.min(12.0, Math.max(1.0, modalZoomScale + delta));
                
                // Aplicar escala a ambas imágenes al mismo tiempo para mantener la coherencia
                imgBase.style.transform = `scale(${modalZoomScale})`;
                imgTarget.style.transform = `scale(${modalZoomScale})`;
                
                if (modalZoomScale === 1.0) {
                    imgBase.style.transformOrigin = "center center";
                    imgTarget.style.transformOrigin = "center center";
                }
            }, { passive: false });

            sliderContainer.addEventListener("mousemove", e => {
                if (modalZoomScale <= 1.0) return;
                
                const rect = sliderContainer.getBoundingClientRect();
                const x = ((e.clientX - rect.left) / rect.width) * 100;
                const y = ((e.clientY - rect.top) / rect.height) * 100;
                
                // Mover el punto de origen del zoom para explorar el área deseada
                imgBase.style.transformOrigin = `${x}% ${y}%`;
                imgTarget.style.transformOrigin = `${x}% ${y}%`;
            });
            
            // Doble clic para resetear zoom al instante
            sliderContainer.addEventListener("dblclick", () => {
                modalZoomScale = 1.0;
                imgBase.style.transform = "scale(1)";
                imgTarget.style.transform = "scale(1)";
                imgBase.style.transformOrigin = "center center";
                imgTarget.style.transformOrigin = "center center";
            });
        });

        // Atajos de Teclado Globales
        window.addEventListener('keydown', e => {
            const modal = document.getElementById("sliderModal");
            if (modal.style.display !== "flex") return;
            
            switch(e.key) {
                case "Escape":
                    closeSliderModal();
                    break;
                case "1": setModalViewMode('render'); break;
                case "2": setModalViewMode('diff'); break;
                case "3": setModalViewMode('hist'); break;
                case "4": setModalViewMode('sobel'); break;
                case "5": setModalViewMode('fft'); break;
                case "ArrowLeft":
                    if (currentModalPromptIndex > 0) {
                        openSliderModal(currentModalModel, currentModalPromptIndex - 1);
                    }
                    break;
                case "ArrowRight":
                    if (currentModalPromptIndex < reportData.prompts.length - 1) {
                        openSliderModal(currentModalModel, currentModalPromptIndex + 1);
                    }
                    break;
            }
        });
