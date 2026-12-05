// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
// Licencia comercial: xeiron.forge@gmail.com

        const reportData = {
            models: """
    html += json.dumps(model_stats, indent=4, ensure_ascii=False)
    html += """,
            prompts: """
    html += json.dumps(prompts_list, indent=4, ensure_ascii=False)
    html += """
        };
        
        let viewMode = 'render'; 
        const activeModels = new Set(Object.keys(reportData.models)); 
        
        // Paginación y filtrado de capas individuales
        let currentModel = "";
        let currentLayerFilter = 'all'; // 'all', 'critical', 'stable'
        let displayedLayersCount = 30;
        let filteredLayersList = [];
        
        // Rellenar checkboxes de filtro
        const filterCheckboxes = document.getElementById("filterCheckboxes");
        Object.keys(reportData.models).forEach(m => {
            const label = document.createElement("label");
            label.className = "checkbox-container";
            
            const isBase = m === "baseline";
            const isMqeca = m === "mqeca_int4";
            
            label.innerHTML = `
                <input type="checkbox" value="${m}" checked onchange="toggleModelFilter('${m}', this.checked)">
                <span style="font-weight:600; color: ${isBase ? 'var(--neon-orange)' : (isMqeca ? 'var(--neon-green)' : 'var(--neon-blue)')}">${m.toUpperCase()}</span>
            `;
            filterCheckboxes.appendChild(label);
        });

        // Rellenar selector del tribunal
        const tribunalModelSelect = document.getElementById("tribunalModelSelect");
        Object.keys(reportData.models).forEach(m => {
            if (m !== "baseline") {
                const optT = document.createElement("option");
                optT.value = m;
                optT.textContent = m;
                tribunalModelSelect.appendChild(optT);
            }
        });
        
        // Asignar primer modelo por defecto para el tribunal
        const nonBaseModels = Object.keys(reportData.models).filter(m => m !== "baseline");
        if (nonBaseModels.length > 0) {
            currentModel = nonBaseModels[0];
            tribunalModelSelect.value = currentModel;
        }

        function toggleModelFilter(model, checked) {
            if (checked) {
                activeModels.add(model);
            } else {
                activeModels.delete(model);
            }
    
        // Renderizador de Chart.js interactivo para el Perfil de Ejecución GPU
        function renderExecutionProfileChart() {
            const ctx = document.getElementById('executionProfileChart').getContext('2d');
            const models = Object.keys(reportData.models).filter(m => m !== 'baseline');
            
            const datasets = {
                attn: [],
                quant: [],
                other: [],
                launch: []
            };
            
            models.forEach(m => {
                const metrics = reportData.models[m];
                const total_gpu = metrics.gpu_kernel_time_ms || 0;
                const attn = metrics.attn_kernel_time_ms || 0;
                const quant = metrics.quant_kernel_time_ms || 0;
                const other = Math.max(0, total_gpu - attn - quant);
                const launch = metrics.launch_overhead_ms || 0;
                
                // Convert to seconds
                datasets.attn.push(attn / 1000.0);
                datasets.quant.push(quant / 1000.0);
                datasets.other.push(other / 1000.0);
                datasets.launch.push(launch / 1000.0);
            });
            
            new Chart(ctx, {
                type: 'bar',
                data: {
                    labels: models.map(m => m.toUpperCase()),
                    datasets: [
                        { label: 'Atención GPU (s)', data: datasets.attn, backgroundColor: '#00f2fe' },
                        { label: 'Cuantización/GEMM GPU (s)', data: datasets.quant, backgroundColor: '#39ff14' },
                        { label: 'Otros Kernels GPU (s)', data: datasets.other, backgroundColor: '#818cf8' },
                        { label: 'Sobrecarga Launch CUDA (s)', data: datasets.launch, backgroundColor: '#ff007f' }
                    ]
                },
                options: {
                    indexAxis: 'y',
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        x: {
                            stacked: true,
                            grid: { color: 'rgba(255,255,255,0.05)' },
                            ticks: { color: '#9ca3af' },
                            title: { display: true, text: 'Tiempo (segundos)', color: '#9ca3af' }
                        },
                        y: {
                            stacked: true,
                            grid: { display: false },
                            ticks: { color: '#f3f4f6', font: { weight: 'bold' } }
                        }
                    },
                    plugins: {
                        legend: { labels: { color: '#f3f4f6' } },
                        tooltip: { mode: 'index', intersect: false }
                    }
                }
            });
        }
        
        // Iniciar gráfico tras cargar todo
        window.addEventListener('DOMContentLoaded', () => {
            renderExecutionProfileChart();
        });

        renderVisor();
        }

        function setViewMode(mode) {
            viewMode = mode;
            document.getElementById("btnModeRender").classList.toggle("active", mode === 'render');
            document.getElementById("btnModeDiff").classList.toggle("active", mode === 'diff');
            document.getElementById("btnModeHist").classList.toggle("active", mode === 'hist');
            document.getElementById("btnModeSobel").classList.toggle("active", mode === 'sobel');
            document.getElementById("btnModeFFT").classList.toggle("active", mode === 'fft');
            
            const expDiv = document.getElementById("modeExplanation");
            if (mode === 'render') {
                expDiv.innerHTML = `🖼️ <strong>Render Original:</strong> Muestra la imagen generada por el modelo de forma directa. Sirve para evaluar estéticamente la composición general, colores y detalles que percibe el ojo humano.`;
            } else if (mode === 'diff') {
                expDiv.innerHTML = `🔥 <strong>Diferencia Píxeles (Heatmap):</strong> Mapa de calor diferencial f&iacute;sico que resalta las diferencias exactas de p&iacute;xeles respecto a la base. Los tonos amarillos y rojos indican las mayores desviaciones.`;
            } else if (mode === 'hist') {
                expDiv.innerHTML = `🎨 <strong>Diferencia Histograma (Color):</strong> Mapa de calor avanzado que emplea retroproyección (Backprojection) de histogramas HSV 2D para evidenciar las discrepancias de distribución de color.`;
            } else if (mode === 'sobel') {
                expDiv.innerHTML = `📐 <strong>Bordes (Sobel):</strong> Aplica un gradiente diferencial de contornos para aislar la geometr&iacute;a de la imagen. Muestra en tonos fucsia/verde si la cuantizaci&oacute;n ha deformado l&iacute;neas f&iacute;sicas, arrugas o detalles geom&eacute;tricos finos.`;
            } else if (mode === 'fft') {
                expDiv.innerHTML = `📊 <strong>Frecuencia (FFT):</strong> Muestra los espectros de magnitud 2D y el perfil radial 1D de decaimiento. Permite evaluar si hay p&eacute;rdida de alta frecuencia (texturas finas, nitidez), lo que se evidencia si la curva del Modelo (azul) cae por debajo de la Base (rosa) en frecuencias altas.`;
            }
            
            renderVisor();
        }

        // Renderizador de Chart.js interactivo para el Perfil de Ejecución GPU
        function renderExecutionProfileChart() {
            const ctx = document.getElementById('executionProfileChart').getContext('2d');
            const models = Object.keys(reportData.models).filter(m => m !== 'baseline');
            
            const datasets = {
                attn: [],
                quant: [],
                other: [],
                launch: []
            };
            
            models.forEach(m => {
                const metrics = reportData.models[m];
                const total_gpu = metrics.gpu_kernel_time_ms || 0;
                const attn = metrics.attn_kernel_time_ms || 0;
                const quant = metrics.quant_kernel_time_ms || 0;
                const other = Math.max(0, total_gpu - attn - quant);
                const launch = metrics.launch_overhead_ms || 0;
                
                // Convert to seconds
                datasets.attn.push(attn / 1000.0);
                datasets.quant.push(quant / 1000.0);
                datasets.other.push(other / 1000.0);
                datasets.launch.push(launch / 1000.0);
            });
            
            new Chart(ctx, {
                type: 'bar',
                data: {
                    labels: models.map(m => m.toUpperCase()),
                    datasets: [
                        { label: 'Atención GPU (s)', data: datasets.attn, backgroundColor: '#00f2fe' },
                        { label: 'Cuantización/GEMM GPU (s)', data: datasets.quant, backgroundColor: '#39ff14' },
                        { label: 'Otros Kernels GPU (s)', data: datasets.other, backgroundColor: '#818cf8' },
                        { label: 'Sobrecarga Launch CUDA (s)', data: datasets.launch, backgroundColor: '#ff007f' }
                    ]
                },
                options: {
                    indexAxis: 'y',
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        x: {
                            stacked: true,
                            grid: { color: 'rgba(255,255,255,0.05)' },
                            ticks: { color: '#9ca3af' },
                            title: { display: true, text: 'Tiempo (segundos)', color: '#9ca3af' }
                        },
                        y: {
                            stacked: true,
                            grid: { display: false },
                            ticks: { color: '#f3f4f6', font: { weight: 'bold' } }
                        }
                    },
                    plugins: {
                        legend: { labels: { color: '#f3f4f6' } },
                        tooltip: { mode: 'index', intersect: false }
                    }
                }
            });
        }
        
        // Iniciar gráfico tras cargar todo
        window.addEventListener('DOMContentLoaded', () => {
            renderExecutionProfileChart();
        });

        // Renderizador del visor masivo continuo

        function renderVisor() {
            const container = document.getElementById("visorPromptsContainer");
            container.innerHTML = "";
            
            const modelsList = Object.keys(reportData.models);
            
            // Separar modelos estándar de modelos MDL
            const stdXeiron = modelsList.filter(m => m !== "baseline" && !m.toLowerCase().includes("mdl") && activeModels.has(m) && (m.toLowerCase().includes("xeiron") || m.toLowerCase().includes("z_image_turbo")));
            const stdGguf = modelsList.filter(m => m !== "baseline" && !m.toLowerCase().includes("mdl") && activeModels.has(m) && m.toLowerCase().includes("gguf"));
            
            const mdlXeiron = modelsList.filter(m => m !== "baseline" && m.toLowerCase().includes("mdl") && activeModels.has(m) && (m.toLowerCase().includes("xeiron") || m.toLowerCase().includes("z_image_turbo")));
            const mdlGguf = modelsList.filter(m => m !== "baseline" && m.toLowerCase().includes("mdl") && activeModels.has(m) && m.toLowerCase().includes("gguf"));
            
            // Helper function to extract parameter size (e.g., 4 from 4b or q4)
            const getParamSize = (name) => {
                const match = name.match(/(?:q|_)(\\d+)(?:b|_|$)/i);
                return match ? parseInt(match[1]) : 99;
            };
            
            stdXeiron.sort((a,b) => getParamSize(a) - getParamSize(b));
            stdGguf.sort((a,b) => getParamSize(a) - getParamSize(b));
            mdlXeiron.sort((a,b) => getParamSize(a) - getParamSize(b));
            mdlGguf.sort((a,b) => getParamSize(a) - getParamSize(b));
            
            const alignModels = (arr1, arr2) => {
                const sizes1 = arr1.map(getParamSize);
                const sizes2 = arr2.map(getParamSize);
                const allSizes = [...new Set([...sizes1, ...sizes2])].sort((a,b) => a - b);
                
                const aligned1 = [];
                const aligned2 = [];
                
                allSizes.forEach(size => {
                    const m1 = arr1.find(m => getParamSize(m) === size);
                    const m2 = arr2.find(m => getParamSize(m) === size);
                    if(m1 || m2) {
                        aligned1.push(m1 || null);
                        aligned2.push(m2 || null);
                    }
                });
                return { aligned1, aligned2 };
            };
            
            const { aligned1: stdRow1, aligned2: stdRow2 } = alignModels(stdXeiron, stdGguf);
            const { aligned1: mdlRow1, aligned2: mdlRow2 } = alignModels(mdlXeiron, mdlGguf);

            reportData.prompts.forEach((p, promptIndex) => {
                const section = document.createElement("div");
                section.className = "prompt-section";
                
                let promptHeaderHtml = `
                    <div style="margin-bottom:1rem;">
                        <h3 style="font-family: 'Outfit', sans-serif; font-size:1.1rem; color:var(--text-bright); margin-bottom:0.5rem; text-transform:uppercase; letter-spacing:1px; display:flex; align-items:center; gap:0.5rem;">
                            <span style="color:var(--brand-accent)">>></span> PROMPT #${p.id}
                        </h3>
                        <div style="font-family: 'Inter', sans-serif; font-size:0.9rem; color:var(--text-muted); background:rgba(255,255,255,0.03); padding:0.75rem; border-radius:6px; border-left:3px solid var(--brand-accent);">
                            ${p.prompt}
                        </div>
                    </div>
                `;
                
                const renderCard = (m) => {
                    if (m === null) return `<div class="visor-card" style="visibility:hidden"></div>`;
                    
                    const mData = reportData.models[m] || {};
                    const isBase = m === "baseline" || m === "baseline-MDL" || m === "baseline-mdl";
                    const borderColor = mData ? mData.color : "#4B5563";
                    
                    let imgSrc = "";
                    if (isBase) {
                        imgSrc = p.images[m] || p.images.baseline || "";
                    } else {
                        if (viewMode === 'diff') imgSrc = p.images_diff[m] || p.images[m];
                        else if (viewMode === 'hist') imgSrc = p.images_diff[m + "_histmap"] || p.images[m];
                        else if (viewMode === 'sobel') imgSrc = p.images_diff[m + "_sobel"] || p.images[m];
                        else if (viewMode === 'fft') imgSrc = p.images_diff[m + "_fft"] || p.images[m];
                        else imgSrc = p.images[m] || "";
                    }
                    
                    let detailsHtml = "";
                    if (isBase) {
                        detailsHtml = `<div style="font-size: 0.85rem; color: var(--text-muted); font-style: italic; margin-top: 0.5rem;">Ground Truth</div>`;
                    } else {
                        const stats = p.metrics[m] || {};
                        const lpips = stats.lpips !== undefined ? stats.lpips.toFixed(4) : "N/A";
                        const ssim = stats.ssim !== undefined ? stats.ssim.toFixed(4) : "0.0000";
                        const fft_loss = stats.fft_loss !== undefined ? stats.fft_loss.toFixed(2) : "N/A";
                        
                        detailsHtml = `
                            <div style="margin-top:0.75rem; padding-top:0.5rem; border-top:1px solid rgba(255,255,255,0.1); font-size:0.8rem;">
                                <div style="display:flex; justify-content:space-between; margin-bottom:0.25rem;">
                                    <span style="color:var(--text-muted)">SSIM:</span>
                                    <strong style="color:var(--neon-blue)">${ssim}</strong>
                                </div>
                                <div style="display:flex; justify-content:space-between; margin-bottom:0.25rem;">
                                    <span style="color:var(--text-muted)">LPIPS:</span>
                                    <strong style="color:var(--neon-green)">${lpips}</strong>
                                </div>
                                <div style="display:flex; justify-content:space-between;">
                                    <span style="color:var(--text-muted)">FFT Loss:</span>
                                    <strong style="color:var(--neon-orange)">${fft_loss}</strong>
                                </div>
                            </div>
                        `;
                    }
                    
                    const clickAction = isBase ? `window.open('${imgSrc}', '_blank')` : `openSliderModal('${m}', ${promptIndex})`;
                    
                    return `
                        <div class="visor-card" style="border-top-color: ${borderColor}">
                            <div class="visor-card-header">${m}</div>
                            ${imgSrc ? `<div class="image-viewport" onclick="${clickAction}"><img src="${imgSrc}"></div>` : `<div style="padding:2rem; text-align:center; color:var(--text-muted)">No Image</div>`}
                            ${detailsHtml}
                        </div>
                    `;
                };
                
                let gridHtml = `<div style="display:flex; flex-direction:column; gap:1.5rem;">`;
                
                // --- MOTOR ESTÁNDAR TRITON ---
                if (stdRow1.length > 0 || stdRow2.length > 0) {
                    gridHtml += `<div style="font-size:0.85rem; font-weight:700; color:var(--neon-blue); text-transform:uppercase; letter-spacing:1px; margin-bottom:0.25rem;">⚡ Motor Estándar Triton</div>`;
                    
                    if (stdRow1.length > 0) {
                        gridHtml += `<div class="visor-grid" style="display:flex; gap:1.5rem; flex-wrap:nowrap; overflow-x:auto; margin-bottom:1rem;">`;
                        gridHtml += renderCard("baseline");
                        stdRow1.forEach(m => { gridHtml += renderCard(m); });
                        gridHtml += `</div>`;
                    }
                    
                    if (stdRow2.length > 0) {
                        gridHtml += `<div class="visor-grid" style="display:flex; gap:1.5rem; flex-wrap:nowrap; overflow-x:auto; margin-bottom:1.5rem;">`;
                        gridHtml += renderCard("baseline");
                        stdRow2.forEach(m => { gridHtml += renderCard(m); });
                        gridHtml += `</div>`;
                    }
                }
                
                // --- MOTOR DE DIFUSIÓN LÍQUIDA MDL ---
                if (mdlRow1.length > 0 || mdlRow2.length > 0) {
                    gridHtml += `<div style="font-size:0.85rem; font-weight:700; color:var(--neon-green); text-transform:uppercase; letter-spacing:1px; margin-top:0.5rem; margin-bottom:0.25rem;">💧 Motor de Difusión Líquida MDL</div>`;
                    
                    let mdlBaseline = "baseline-MDL";
                    if (!reportData.models["baseline-MDL"] && reportData.models["baseline-mdl"]) mdlBaseline = "baseline-mdl";
                    else if (!reportData.models["baseline-MDL"]) mdlBaseline = "baseline";
                    
                    if (mdlRow1.length > 0) {
                        gridHtml += `<div class="visor-grid" style="display:flex; gap:1.5rem; flex-wrap:nowrap; overflow-x:auto; margin-bottom:1rem;">`;
                        gridHtml += renderCard(mdlBaseline);
                        mdlRow1.forEach(m => { gridHtml += renderCard(m); });
                        gridHtml += `</div>`;
                    }
                    
                    if (mdlRow2.length > 0) {
                        gridHtml += `<div class="visor-grid" style="display:flex; gap:1.5rem; flex-wrap:nowrap; overflow-x:auto;">`;
                        gridHtml += renderCard(mdlBaseline);
                        mdlRow2.forEach(m => { gridHtml += renderCard(m); });
                        gridHtml += `</div>`;
                    }
                }
                
                gridHtml += `</div>`;
                section.innerHTML = promptHeaderHtml + gridHtml;
                container.appendChild(section);
            });
        }


        // Toggle del panel del Tribunal
        let tribunalExpanded = false;
        function toggleTribunal() {
            const content = document.getElementById("tribunalContent");
            const arrow = document.getElementById("tribunalArrow");
            tribunalExpanded = !tribunalExpanded;
            if (tribunalExpanded) {
                content.classList.add("expanded");
                arrow.classList.add("rotated");
                updateTribunalTable();
                updateTribunalModel();
            } else {
                content.classList.remove("expanded");
                arrow.classList.remove("rotated");
            }
        }

        // Actualizar tabla del Tribunal
        function updateTribunalTable() {
            const model = tribunalModelSelect.value;
            const mData = reportData.models[model];
            if (!mData) return;

            const tbody = document.getElementById("tribunalTableBody");
            tbody.innerHTML = "";

            const warningBox = document.getElementById("criticalWarningBox");
            const layerList = document.getElementById("criticalLayersList");
            layerList.innerHTML = "";

            if (mData.criticas && mData.criticas.length > 0) {
                warningBox.style.display = "block";
                mData.criticas.forEach(c => {
                    const div = document.createElement("div");
                    div.className = "critical-item";
                    div.innerHTML = `
                        <span style="font-family:monospace; font-weight:600; color:#ff85b3;">${c.capa}</span>
                        <span style="font-family:monospace; font-weight:bold;">SQNR: ${c.sqnr.toFixed(2)} dB</span>
                    `;
                    layerList.appendChild(div);
                });
            } else {
                warningBox.style.display = "none";
            }

            if (mData.blocks && Object.keys(mData.blocks).length > 0) {
                const sortedBlocks = Object.keys(mData.blocks).sort((a,b) => {
                    const getNum = str => parseInt(str.replace(/[^0-9]/g, '')) || 0;
                    return getNum(a) - getNum(b);
                });

                sortedBlocks.forEach(b => {
                    const blockMetrics = mData.blocks[b];
                    const tr = document.createElement("tr");
                    const sqnrClass = blockMetrics.sqnr < 15.0 ? 'bad-text' : (blockMetrics.sqnr > 20.0 ? 'good-text' : '');
                    const condStr = blockMetrics.cond > 900.0 ? 'inf (OOM)' : blockMetrics.cond.toFixed(2);

                    tr.innerHTML = `
                        <td style="font-weight:600;">${b}</td>
                        <td style="color:var(--text-muted);">Capas del Bloque</td>
                        <td style="font-family:monospace;">${blockMetrics.mse.toFixed(6)}</td>
                        <td style="font-family:monospace;" class="${sqnrClass}">${blockMetrics.sqnr.toFixed(2)} dB</td>
                        <td style="font-family:monospace;">${blockMetrics.ortho.toFixed(4)}</td>
                        <td style="font-family:monospace;">${condStr}</td>
                    `;
                    tbody.appendChild(tr);
                });
            } else {
                tbody.innerHTML = `<tr><td colspan="6" style="text-align:center; color:var(--text-muted); padding:2rem;">Este modelo no contiene escáner de profundidad de pesos.</td></tr>`;
            }
        }

        // --- SISTEMA DE VISOR DE TARJETAS POR CAPA (UNIFICACIÓN WEB ANTIGUA) ---
        function updateTribunalModel() {
            currentModel = tribunalModelSelect.value;
            displayedLayersCount = 30;
            applyLayersFiltersAndRender();
        }

        function setLayerFilter(filter) {
            currentLayerFilter = filter;
            document.getElementById("tabAllLayers").classList.toggle("active", filter === 'all');
            document.getElementById("tabCriticalLayers").classList.toggle("active", filter === 'critical');
            document.getElementById("tabStableLayers").classList.toggle("active", filter === 'stable');
            displayedLayersCount = 30;
            applyLayersFiltersAndRender();
        }

        function filterLayers() {
            displayedLayersCount = 30;
            applyLayersFiltersAndRender();
        }

        function applyLayersFiltersAndRender() {
            const mData = reportData.models[currentModel];
            if (!mData || !mData.capas) {
                document.getElementById("layersCardsGrid").innerHTML = `<div style="grid-column: 1/-1; text-align:center; color:var(--text-muted); padding:2rem;">Sin datos de capas para este modelo.</div>`;
                document.getElementById("loadMoreContainer").style.display = "none";
                return;
            }

            const searchVal = document.getElementById("layerSearchInput").value.toLowerCase();
            
            // 1. Filtrar capas
            filteredLayersList = mData.capas.filter(c => {
                // Filtro por texto
                if (searchVal && !c.capa.toLowerCase().includes(searchVal)) {
                    return false;
                }
                
                // Filtro por estado/fidelidad
                if (currentLayerFilter === 'critical') {
                    return c.sqnr < 15.0;
                } else if (currentLayerFilter === 'stable') {
                    return c.sqnr >= 20.0;
                }
                
                return true;
            });

            renderLayerCards();
        }

        function renderLayerCards() {
            const grid = document.getElementById("layersCardsGrid");
            grid.innerHTML = "";

            if (filteredLayersList.length === 0) {
                grid.innerHTML = `<div style="grid-column: 1/-1; text-align:center; color:var(--text-muted); padding:2rem;">No se encontraron capas que coincidan con los criterios.</div>`;
                document.getElementById("loadMoreContainer").style.display = "none";
                return;
            }

            // Paginación de tarjetas
            const listToRender = filteredLayersList.slice(0, displayedLayersCount);
            
            listToRender.forEach(c => {
                const card = document.createElement("div");
                card.className = "layer-card-wrapper";
                
                let badgeClass = "badge-stable";
                let badgeText = "Estable";
                if (c.sqnr < 15.0) {
                    badgeClass = "badge-critical";
                    badgeText = "Riesgo Crítico";
                } else if (c.sqnr < 20.0) {
                    badgeClass = "badge-intermediate";
                    badgeText = "Precisión Intermedia";
                }

                // Generar ruta de imagen KDE ( onerror la oculta si no existe en disco )
                const cleanImgName = c.capa.replaceAll('.', '_') + '_kde.png';
                const imgPath = `plots/${cleanImgName}`;

                card.innerHTML = `
                    <div class="layer-card-header">
                        <div class="layer-card-title" title="${c.capa}">${c.capa}</div>
                        <span class="layer-badge ${badgeClass}">${badgeText}</span>
                    </div>
                    <div class="layer-card-body">
                        <!-- Imagen KDE si existe -->
                        <img class="layer-plot-img" src="${imgPath}" alt="Plot ${c.capa}" onerror="this.style.display='none'">
                        
                        <div class="layer-metrics-grid">
                            <div class="layer-metric-item">
                                <span class="stat-label-inner">SQNR</span>
                                <span class="stat-val-inner" style="color:${c.sqnr < 15.0 ? 'var(--neon-pink)' : (c.sqnr >= 20.0 ? 'var(--neon-green)' : 'var(--neon-orange)')};">${c.sqnr.toFixed(2)} dB</span>
                            </div>
                            <div class="layer-metric-item">
                                <span class="stat-label-inner">Coseno</span>
                                <span class="stat-val-inner">${c.cos.toFixed(6)}</span>
                            </div>
                            <div class="layer-metric-item">
                                <span class="stat-label-inner">MSE</span>
                                <span class="stat-val-inner">${c.mse.toFixed(6)}</span>
                            </div>
                            <div class="layer-metric-item">
                                <span class="stat-label-inner">Shape</span>
                                <span class="stat-val-inner" style="font-size:0.65rem;">${c.shape}</span>
                            </div>
                            <div class="layer-metric-item" style="grid-column: span 2;">
                                <span class="stat-label-inner">Tipo Datos</span>
                                <span class="stat-val-inner" style="color:var(--neon-blue);">${c.dtype}</span>
                            </div>
                        </div>
                    </div>
                `;
                grid.appendChild(card);
            });

            // Control de botón "Cargar más"
            const loadMoreBtn = document.getElementById("loadMoreContainer");
            if (displayedLayersCount < filteredLayersList.length) {
                loadMoreBtn.style.display = "block";
            } else {
                loadMoreBtn.style.display = "none";
            }
        }

        function loadMoreLayers() {
            displayedLayersCount += 30;
            renderLayerCards();
        }

        // Inicializar visor continuo

        // Renderizador de Chart.js interactivo para el Perfil de Ejecución GPU
        function renderExecutionProfileChart() {
            const ctx = document.getElementById('executionProfileChart').getContext('2d');
            const models = Object.keys(reportData.models).filter(m => m !== 'baseline');
            
            const datasets = {
                attn: [],
                quant: [],
                other: [],
                launch: []
            };
            
            models.forEach(m => {
                const metrics = reportData.models[m];
                const total_gpu = metrics.gpu_kernel_time_ms || 0;
                const attn = metrics.attn_kernel_time_ms || 0;
                const quant = metrics.quant_kernel_time_ms || 0;
                const other = Math.max(0, total_gpu - attn - quant);
                const launch = metrics.launch_overhead_ms || 0;
                
                // Convert to seconds
                datasets.attn.push(attn / 1000.0);
                datasets.quant.push(quant / 1000.0);
                datasets.other.push(other / 1000.0);
                datasets.launch.push(launch / 1000.0);
            });
            
            new Chart(ctx, {
                type: 'bar',
                data: {
                    labels: models.map(m => m.toUpperCase()),
                    datasets: [
                        { label: 'Atención GPU (s)', data: datasets.attn, backgroundColor: '#00f2fe' },
                        { label: 'Cuantización/GEMM GPU (s)', data: datasets.quant, backgroundColor: '#39ff14' },
                        { label: 'Otros Kernels GPU (s)', data: datasets.other, backgroundColor: '#818cf8' },
                        { label: 'Sobrecarga Launch CUDA (s)', data: datasets.launch, backgroundColor: '#ff007f' }
                    ]
                },
                options: {
                    indexAxis: 'y',
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        x: {
                            stacked: true,
                            grid: { color: 'rgba(255,255,255,0.05)' },
                            ticks: { color: '#9ca3af' },
                            title: { display: true, text: 'Tiempo (segundos)', color: '#9ca3af' }
                        },
                        y: {
                            stacked: true,
                            grid: { display: false },
                            ticks: { color: '#f3f4f6', font: { weight: 'bold' } }
                        }
                    },
                    plugins: {
                        legend: { labels: { color: '#f3f4f6' } },
                        tooltip: { mode: 'index', intersect: false }
                    }
                }
            });
        }
        
        // Iniciar grafico tras cargar todo
        window.addEventListener('DOMContentLoaded', () => {
            renderExecutionProfileChart();
        });

        renderVisor();

        // Zoom interactivo que sigue la posicion del puntero del raton
        document.addEventListener('mousemove', e => {
            const viewport = e.target.closest('.image-viewport');
            if (!viewport) return;
            const img = viewport.querySelector('img');
            if (!img) return;
            
            const rect = viewport.getBoundingClientRect();
            const x = ((e.clientX - rect.left) / rect.width) * 100;
            const y = ((e.clientY - rect.top) / rect.height) * 100;
            img.style.transformOrigin = `${x}% ${y}%`;
        });
