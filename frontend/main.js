document.addEventListener('DOMContentLoaded', () => {
    // State management
    const state = {
        selectedInspectFile: null, // Single path or file object
        jobs: [],                  // List of all background jobs
        selectedJobId: null,       // Currently active selected job ID showing logs
        pollInterval: null,
        lastLogLength: 0
    };

    // Encapsulate files manager states for Video and Photo
    const fileStates = {
        video: [],
        photo: []
    };

    // DOM Elements
    const systemStatusEl = document.getElementById('system-status');
    const tabs = document.querySelectorAll('.nav-tab');
    const tabContents = document.querySelectorAll('.tab-content');
    
    // Shared Queue selectors
    const queueContainer = document.getElementById('queue-container');
    const btnClearCompleted = document.getElementById('btn-clear-completed');
    const badgeRunningStatus = document.getElementById('badge-running-status');
    const terminalJobTitle = document.getElementById('terminal-job-title');
    const consoleOutput = document.getElementById('console-output');
    const btnClearConsole = document.getElementById('btn-clear-console');

    // TAB 3: Inspect elements
    const inspectDropZone = document.getElementById('inspect-drop-zone');
    const btnBrowseInspectFile = document.getElementById('btn-browse-inspect-file');
    const inspectFileInput = document.getElementById('inspect-file-input');
    const selectedInspectFileEl = document.getElementById('selected-inspect-file');
    const inspectFilenameText = document.getElementById('inspect-filename');
    const btnClearInspect = document.getElementById('btn-clear-inspect');
    const btnInspect = document.getElementById('btn-inspect');
    const inspectResultsSection = document.getElementById('inspect-results-section');
    const inspectReportOutput = document.getElementById('inspect-report-output');

    // API Base URL
    const API_BASE = window.location.origin;

    // ==========================================================================
    // INITIALIZATION
    // ==========================================================================
    async function init() {
        // Tab routing
        setupTabs();
        
        // Setup slider syncs for both Video and Photo
        setupSliderSync(
            document.getElementById('count-slider-video'),
            document.getElementById('count-number-video'),
            document.getElementById('count-value-video')
        );
        setupSliderSync(
            document.getElementById('count-slider-photo'),
            document.getElementById('count-number-photo'),
            document.getElementById('count-value-photo')
        );

        // Setup file managers for both Video and Photo
        setupFileManager('video');
        setupFileManager('photo');

        // Setup GPS group toggle switches
        setupGpsToggle('gps-mode-video', 'cities-group-video');
        setupGpsToggle('gps-mode-photo', 'cities-group-photo');

        // Setup folder pickers (read data-target and fill input)
        const browseFolderBtns = document.querySelectorAll('.btn-browse-folder');
        browseFolderBtns.forEach(btn => {
            btn.addEventListener('click', async () => {
                const targetId = btn.getAttribute('data-target');
                const targetInput = document.getElementById(targetId);
                try {
                    const res = await fetch(`${API_BASE}/api/browse-folder`, { method: 'POST' });
                    if (res.ok) {
                        const data = await res.json();
                        if (data.folder) {
                            targetInput.value = data.folder;
                        }
                    }
                } catch (err) {
                    console.error('Folder picker error:', err);
                }
            });
        });

        // Run buttons bindings
        setupRunButtons();

        // Drag and drop handler for Inspect
        setupInspectDragAndDrop();

        // Clear completed jobs button
        btnClearCompleted.addEventListener('click', async () => {
            try {
                const res = await fetch(`${API_BASE}/api/queue/clear`, { method: 'POST' });
                if (res.ok) {
                    await fetchQueueJobs();
                }
            } catch (err) {
                console.error(err);
            }
        });

        // Console helpers
        btnClearConsole.addEventListener('click', () => {
            consoleOutput.innerHTML = '<div class="console-line system">Console effacée.</div>';
            state.lastLogLength = 0;
        });

        // Load configuration and status
        await loadConfig();

        // Start Queue Polling loop
        startQueuePolling();
    }

    // Tab switcher supporting shared Queue/Console layout
    function setupTabs() {
        const generatorLayout = document.getElementById('generator-layout');
        const tabInspect = document.getElementById('tab-inspect');

        tabs.forEach(tab => {
            tab.addEventListener('click', () => {
                const targetTabId = tab.getAttribute('data-tab');
                
                tabs.forEach(t => t.classList.remove('active'));
                tab.classList.add('active');
                
                if (targetTabId === 'tab-inspect') {
                    generatorLayout.style.display = 'none';
                    tabInspect.classList.add('active');
                } else {
                    generatorLayout.style.display = 'grid';
                    tabInspect.classList.remove('active');
                    
                    tabContents.forEach(tc => {
                        if (tc.id === targetTabId) {
                            tc.classList.add('active');
                        } else if (tc.id !== 'tab-inspect') {
                            tc.classList.remove('active');
                        }
                    });
                }
            });
        });
    }

    // Slider & Number synchronization
    function setupSliderSync(sliderEl, numberEl, badgeEl) {
        sliderEl.addEventListener('input', (e) => {
            numberEl.value = e.target.value;
            badgeEl.textContent = e.target.value;
        });

        numberEl.addEventListener('input', (e) => {
            let val = parseInt(e.target.value);
            if (isNaN(val)) val = 1;
            if (val < 1) val = 1;
            if (val > 500) val = 500;
            sliderEl.value = val;
            badgeEl.textContent = val;
        });
    }

    // GPS show/hide switcher
    function setupGpsToggle(radioName, groupElId) {
        const inputs = document.querySelectorAll(`input[name="${radioName}"]`);
        const groupEl = document.getElementById(groupElId);
        inputs.forEach(input => {
            input.addEventListener('change', (e) => {
                if (e.target.value === 'no-gps') {
                    groupEl.style.display = 'none';
                } else {
                    groupEl.style.display = 'block';
                }
            });
        });
    }

    // Load setup and config from Backend API
    async function loadConfig() {
        try {
            const res = await fetch(`${API_BASE}/api/config`);
            if (!res.ok) throw new Error('Impossible de charger la config.');
            const data = await res.json();

            // Set system status indicator
            const hasIssues = data.dependencies_status.includes('❌');
            if (hasIssues) {
                systemStatusEl.innerHTML = `<span class="status-dot-error"></span> Alerte Dépendances`;
                systemStatusEl.title = data.dependencies_status;
                writeToConsole(`⚠️ Attention: Problèmes détectés avec les dépendances :\n${data.dependencies_status}`, 'warning');
            } else {
                systemStatusEl.innerHTML = `<span class="status-dot-ok"></span> Système OK`;
                systemStatusEl.title = data.dependencies_status;
                writeToConsole(`✅ Dépendances vérifiées :\n${data.dependencies_status}`, 'success');
            }

            // Populate cities checkboxes for both Video and Photo pools
            const containers = [
                document.getElementById('cities-checkboxes-video'),
                document.getElementById('cities-checkboxes-photo')
            ];
            
            if (data.cities && data.cities.length > 0) {
                containers.forEach(container => {
                    if (!container) return;
                    container.innerHTML = '';
                    data.cities.forEach(city => {
                        const label = document.createElement('label');
                        label.className = 'checkbox-container';
                        
                        const input = document.createElement('input');
                        input.type = 'checkbox';
                        input.checked = true;
                        input.value = city;
                        input.className = 'city-chk';
                        
                        const checkmark = document.createElement('span');
                        checkmark.className = 'checkmark';
                        
                        label.appendChild(input);
                        label.appendChild(checkmark);
                        label.appendChild(document.createTextNode(city));
                        
                        container.appendChild(label);
                    });
                });
            } else {
                containers.forEach(container => {
                    if (container) container.innerHTML = '<div class="loading-placeholder text-danger">⚠️ cities.json manquant. GPS désactivé.</div>';
                });
            }

            // Set default output folders
            if (data.default_out_dir) {
                document.getElementById('out-dir-video').value = data.default_out_dir;
                document.getElementById('out-dir-photo').value = data.default_out_dir;
            }

        } catch (err) {
            console.error(err);
            systemStatusEl.innerHTML = `<span class="status-dot-error"></span> API déconnectée`;
            writeToConsole(`❌ Erreur de connexion au serveur API local. Assurez-vous que api_server.py est lancé.`, 'error');
        }
    }

    // Helper to log in console output
    function writeToConsole(message, type = 'info') {
        const line = document.createElement('div');
        line.className = `console-line ${type}`;
        line.textContent = message;
        consoleOutput.appendChild(line);
        consoleOutput.scrollTop = consoleOutput.scrollHeight;
    }

    function getFilenameFromPath(path) {
        return path.split(/[/\\]/).pop();
    }

    // ==========================================================================
    // ENCAPSULATED FILE MANAGERS (Video & Photo)
    // ==========================================================================

    function setupFileManager(type) {
        const dropZone = document.getElementById(`file-drop-zone-${type}`);
        const browseBtn = document.getElementById(`btn-browse-files-${type}`);
        const fileInput = document.getElementById(`input-files-${type}`);
        const listContainer = document.getElementById(`selected-files-list-${type}`);
        const countTxt = document.getElementById(`files-count-${type}`);
        const clearBtn = document.getElementById(`btn-clear-files-${type}`);
        const listUl = document.getElementById(`files-list-ul-${type}`);

        // Native folder/file browse click
        browseBtn.addEventListener('click', async () => {
            try {
                const res = await fetch(`${API_BASE}/api/browse-files`, { method: 'POST' });
                if (!res.ok) throw new Error();
                const data = await res.json();
                if (data.files && data.files.length > 0) {
                    addFiles(data.files);
                }
            } catch (err) {
                fileInput.click();
            }
        });

        // Standard HTML input fallback
        fileInput.addEventListener('change', async (e) => {
            const files = Array.from(e.target.files);
            if (files.length === 0) return;
            await uploadFilesToServer(files);
        });

        // Drag & drop
        ['dragenter', 'dragover'].forEach(name => {
            dropZone.addEventListener(name, (e) => {
                e.preventDefault();
                dropZone.classList.add('dragover');
            });
        });
        ['dragleave', 'drop'].forEach(name => {
            dropZone.addEventListener(name, (e) => {
                e.preventDefault();
                dropZone.classList.remove('dragover');
            });
        });
        dropZone.addEventListener('drop', async (e) => {
            const files = Array.from(e.dataTransfer.files).filter(f => {
                if (type === 'video') {
                    return f.type.startsWith('video/') || f.name.endsWith('.mov') || f.name.endsWith('.mp4');
                } else {
                    return f.type.startsWith('image/') || f.name.endsWith('.jpg') || f.name.endsWith('.jpeg') || f.name.endsWith('.png') || f.name.endsWith('.heic');
                }
            });
            if (files.length > 0) {
                await uploadFilesToServer(files);
            }
        });

        // Clear files list
        clearBtn.addEventListener('click', () => {
            fileStates[type] = [];
            renderList();
        });

        async function uploadFilesToServer(files) {
            writeToConsole(`Transfert de ${files.length} fichier(s) vers le serveur local...`, 'info');
            const formData = new FormData();
            files.forEach(f => formData.append('files', f));
            try {
                const res = await fetch(`${API_BASE}/api/upload`, { method: 'POST', body: formData });
                if (!res.ok) throw new Error("Erreur de transfert");
                const data = await res.json();
                addFiles(data.paths);
                writeToConsole(`✅ Fichiers importés sur le serveur.`, 'success');
            } catch (err) {
                writeToConsole(`❌ Échec de l'import : ${err.message}`, 'error');
            }
        }

        function addFiles(paths) {
            paths.forEach(p => {
                if (!fileStates[type].includes(p)) {
                    fileStates[type].push(p);
                }
            });
            renderList();
        }

        function renderList() {
            listUl.innerHTML = '';
            if (fileStates[type].length > 0) {
                listContainer.style.display = 'block';
                countTxt.textContent = `${fileStates[type].length} fichier(s) sélectionné(s)`;
                fileStates[type].forEach((filePath, idx) => {
                    const li = document.createElement('li');
                    
                    const info = document.createElement('div');
                    info.className = 'file-info';
                    
                    const nameSpan = document.createElement('span');
                    nameSpan.className = 'file-name';
                    nameSpan.textContent = getFilenameFromPath(filePath);
                    nameSpan.title = filePath;
                    
                    info.appendChild(nameSpan);
                    
                    const removeBtn = document.createElement('button');
                    removeBtn.className = 'btn-remove-file';
                    removeBtn.innerHTML = '&times;';
                    removeBtn.addEventListener('click', () => {
                        fileStates[type].splice(idx, 1);
                        renderList();
                    });
                    
                    li.appendChild(info);
                    li.appendChild(removeBtn);
                    listUl.appendChild(li);
                });
            } else {
                listContainer.style.display = 'none';
            }
        }
    }

    // ==========================================================================
    // EXECUTION & QUEUE ADDITION
    // ==========================================================================

    function setupRunButtons() {
        const runBtns = document.querySelectorAll('.btn-run');
        runBtns.forEach(btn => {
            btn.addEventListener('click', async () => {
                const type = btn.getAttribute('data-type'); // "video" or "photo"
                
                if (fileStates[type].length === 0) {
                    alert(`⚠️ Aucun fichier ${type === 'video' ? 'vidéo' : 'photo'} source sélectionné.`);
                    return;
                }

                const outDirInput = document.getElementById(`out-dir-${type}`);
                const outDir = outDirInput.value.trim();
                if (!outDir) {
                    alert('⚠️ Le dossier de sortie ne peut pas être vide.');
                    return;
                }

                // Gather GPS mode and cities
                const gpsMode = document.querySelector(`input[name="gps-mode-${type}"]:checked`).value;
                let selectedCities = [];
                
                if (gpsMode === 'with-gps') {
                    const checkedCities = document.querySelectorAll(`#cities-checkboxes-${type} .city-chk:checked`);
                    selectedCities = Array.from(checkedCities).map(chk => chk.value);
                    if (selectedCities.length === 0) {
                        alert('⚠️ Veuillez sélectionner au moins une ville pour le pool GPS.');
                        return;
                    }
                }

                const prefix = document.getElementById(`prefix-${type}`).value.trim() || type;
                const countSlider = document.getElementById(`count-slider-${type}`);
                const count = parseInt(countSlider.value) || 10;

                // Advanced parameters
                const enableFlip = document.getElementById(`enable-flip-${type}`).checked;
                const enableSpeedEl = document.getElementById(`enable-speed-${type}`);
                const enableSpeed = enableSpeedEl ? enableSpeedEl.checked : false;

                const payload = {
                    type: type,
                    input_files: fileStates[type],
                    count: count,
                    out_dir: outDir,
                    prefix: prefix,
                    selected_cities: selectedCities,
                    enable_speed: enableSpeed,
                    enable_flip: enableFlip
                };

                try {
                    const res = await fetch(`${API_BASE}/api/queue/add`, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(payload)
                    });

                    if (!res.ok) {
                        const errData = await res.json();
                        throw new Error(errData.detail || 'Erreur lors de l\'ajout.');
                    }

                    const data = await res.json();
                    
                    // Clear list in UI
                    fileStates[type] = [];
                    document.getElementById(`selected-files-list-${type}`).style.display = 'none';
                    
                    // Auto-select the first job in console logs
                    if (data.jobs && data.jobs.length > 0) {
                        selectJob(data.jobs[0].id);
                    }
                    
                    // Refresh queue dashboard
                    await fetchQueueJobs();

                } catch (err) {
                    alert(`❌ Échec de l'ajout à la file d'attente : ${err.message}`);
                }
            });
        });
    }

    // ==========================================================================
    // QUEUE POLLING & RENDER
    // ==========================================================================

    function startQueuePolling() {
        if (state.pollInterval) clearInterval(state.pollInterval);
        state.pollInterval = setInterval(fetchQueueJobs, 1000);
    }

    async function fetchQueueJobs() {
        try {
            const res = await fetch(`${API_BASE}/api/queue/jobs`);
            if (!res.ok) throw new Error('Erreur réseau.');
            const jobs = await res.json();
            state.jobs = jobs;
            
            // Render job list
            renderQueue();
            
            // If a job is selected, refresh its logs
            if (state.selectedJobId) {
                const selectedJob = state.jobs.find(j => j.id === state.selectedJobId);
                if (selectedJob) {
                    renderJobLogs(selectedJob);
                } else {
                    state.selectedJobId = null;
                    state.lastLogLength = 0;
                    consoleOutput.innerHTML = '<div class="console-line system">Sélectionnez une tâche pour voir ses logs.</div>';
                    terminalJobTitle.textContent = 'Sélectionnez une tâche';
                    badgeRunningStatus.style.display = 'none';
                }
            } else if (jobs.length > 0) {
                // Auto-select running or most recent job by default
                const runningJob = jobs.find(j => j.status === 'running');
                if (runningJob) {
                    selectJob(runningJob.id);
                } else {
                    selectJob(jobs[0].id);
                }
            }
        } catch (err) {
            console.error('Queue polling error:', err);
        }
    }

    function renderQueue() {
        const emptyState = document.getElementById('queue-empty-state');
        
        // Remove old cards
        const existingCards = queueContainer.querySelectorAll('.job-card');
        existingCards.forEach(c => c.remove());
        
        if (state.jobs.length === 0) {
            emptyState.style.display = 'block';
            return;
        }
        
        emptyState.style.display = 'none';
        
        // Render cards in reverse order (most recent first)
        state.jobs.slice().reverse().forEach(job => {
            const card = document.createElement('div');
            card.className = `job-card ${state.selectedJobId === job.id ? 'active' : ''}`;
            card.addEventListener('click', () => selectJob(job.id));
            
            const header = document.createElement('div');
            header.className = 'job-card-header';
            
            const title = document.createElement('span');
            title.className = 'job-title';
            title.textContent = job.filename;
            title.title = job.filename;
            
            const meta = document.createElement('span');
            meta.className = 'job-meta';
            meta.textContent = `${job.count} var.`;
            
            header.appendChild(title);
            header.appendChild(meta);
            
            const body = document.createElement('div');
            body.className = 'job-card-body';
            
            const typeIcon = job.type === 'video' ? '🎥' : '📸';
            const path = document.createElement('span');
            path.className = 'job-path';
            path.textContent = `${typeIcon} ${getFilenameFromPath(job.out_dir)} [${job.prefix}]`;
            path.title = job.out_dir;
            
            const statusRow = document.createElement('div');
            statusRow.className = 'job-status-row';
            
            const badge = document.createElement('span');
            badge.className = `job-status-badge ${job.status}`;
            
            let statusText = job.status;
            if (job.status === 'queued') statusText = 'En attente';
            else if (job.status === 'running') statusText = 'En cours';
            else if (job.status === 'completed') statusText = 'Terminé';
            else if (job.status === 'failed') statusText = 'Échoué';
            else if (job.status === 'cancelled') statusText = 'Annulé';
            badge.textContent = statusText;
            
            statusRow.appendChild(badge);
            
            if (job.status === 'queued' || job.status === 'running') {
                const cancelBtn = document.createElement('button');
                cancelBtn.className = 'btn-job-cancel';
                cancelBtn.innerHTML = '✕';
                cancelBtn.title = 'Annuler la tâche';
                cancelBtn.addEventListener('click', async (e) => {
                    e.stopPropagation();
                    if (confirm(`Voulez-vous annuler le traitement de ${job.filename} ?`)) {
                        try {
                            await fetch(`${API_BASE}/api/queue/job/${job.id}/cancel`, { method: 'POST' });
                            await fetchQueueJobs();
                        } catch (err) {
                            console.error(err);
                        }
                    }
                });
                statusRow.appendChild(cancelBtn);
            }
            
            body.appendChild(path);
            body.appendChild(statusRow);
            
            card.appendChild(header);
            card.appendChild(body);
            
            if (job.status === 'running') {
                const progressDiv = document.createElement('div');
                progressDiv.className = 'job-card-progress';
                
                const barBg = document.createElement('div');
                barBg.className = 'job-progress-bar-bg';
                
                const barFill = document.createElement('div');
                barFill.className = 'job-progress-bar-fill';
                barFill.style.width = `${Math.floor(job.progress * 100)}%`;
                
                barBg.appendChild(barFill);
                progressDiv.appendChild(barBg);
                card.appendChild(progressDiv);
            }
            
            queueContainer.appendChild(card);
        });
    }

    function selectJob(jobId) {
        if (state.selectedJobId === jobId) return;
        state.selectedJobId = jobId;
        state.lastLogLength = 0;
        consoleOutput.innerHTML = '';
        
        const cards = queueContainer.querySelectorAll('.job-card');
        cards.forEach(c => c.classList.remove('active'));
        
        const job = state.jobs.find(j => j.id === jobId);
        if (job) {
            renderJobLogs(job);
        }
        renderQueue();
    }

    function renderJobLogs(job) {
        const typeIcon = job.type === 'video' ? '🎥' : '📸';
        terminalJobTitle.textContent = `${typeIcon} ${job.filename} [${job.prefix}]`;
        
        if (job.status === 'running') {
            badgeRunningStatus.style.display = 'inline-block';
            badgeRunningStatus.textContent = `En cours (${Math.floor(job.progress * 100)}%)`;
        } else {
            badgeRunningStatus.style.display = 'none';
        }
        
        if (job.logs.length !== state.lastLogLength) {
            if (job.logs.length < state.lastLogLength) {
                consoleOutput.innerHTML = '';
                state.lastLogLength = 0;
            }
            
            for (let i = state.lastLogLength; i < job.logs.length; i++) {
                const logMsg = job.logs[i];
                let type = 'info';
                if (logMsg.includes('✅')) type = 'success';
                else if (logMsg.includes('⚠️')) type = 'warning';
                else if (logMsg.includes('❌')) type = 'error';
                else if (logMsg.startsWith('🚀') || logMsg.startsWith('═') || logMsg.startsWith(' TÂCHE') || logMsg.includes('Début')) type = 'header';
                
                const line = document.createElement('div');
                line.className = `console-line ${type}`;
                line.textContent = logMsg;
                consoleOutput.appendChild(line);
            }
            
            state.lastLogLength = job.logs.length;
            
            // Append final report on completion
            if ((job.status === 'completed' || job.status === 'failed') && job.report && state.lastLogLength === job.logs.length) {
                if (!consoleOutput.textContent.includes('TÂCHE TERMINÉE')) {
                    const separator = document.createElement('div');
                    separator.className = 'console-line header';
                    separator.textContent = '═'.repeat(56);
                    consoleOutput.appendChild(separator);
                    
                    const reportLines = job.report.split('\n');
                    reportLines.forEach(rl => {
                        const line = document.createElement('div');
                        line.className = 'console-line info';
                        line.textContent = rl;
                        consoleOutput.appendChild(line);
                    });
                }
            }
            
            consoleOutput.scrollTop = consoleOutput.scrollHeight;
        }
    }

    // ==========================================================================
    // EXECUTION: METADATA INSPECTION
    // ==========================================================================

    function setupInspectDragAndDrop() {
        ['dragenter', 'dragover'].forEach(name => {
            inspectDropZone.addEventListener(name, (e) => {
                e.preventDefault();
                inspectDropZone.classList.add('dragover');
            });
        });
        ['dragleave', 'drop'].forEach(name => {
            inspectDropZone.addEventListener(name, (e) => {
                e.preventDefault();
                inspectDropZone.classList.remove('dragover');
            });
        });
        inspectDropZone.addEventListener('drop', async (e) => {
            const files = Array.from(e.dataTransfer.files).filter(f => f.type.startsWith('video/') || f.type.startsWith('image/') || f.name.endsWith('.mov') || f.name.endsWith('.mp4') || f.name.endsWith('.jpg') || f.name.endsWith('.jpeg') || f.name.endsWith('.png') || f.name.endsWith('.heic'));
            if (files.length > 0) {
                await uploadInspectFile(files[0]);
            }
        });

        btnBrowseInspectFile.addEventListener('click', async () => {
            try {
                const res = await fetch(`${API_BASE}/api/browse-files`, { method: 'POST' });
                if (res.ok) {
                    const data = await res.json();
                    if (data.files && data.files.length > 0) {
                        setInspectFile({ path: data.files[0], name: getFilenameFromPath(data.files[0]) });
                    }
                }
            } catch (err) {
                inspectFileInput.click();
            }
        });

        inspectFileInput.addEventListener('change', async (e) => {
            const files = Array.from(e.target.files);
            if (files.length > 0) {
                await uploadInspectFile(files[0]);
            }
        });
    }

    async function uploadInspectFile(file) {
        writeToConsole(`Transfert du fichier à inspecter...`, 'info');
        const formData = new FormData();
        formData.append('files', file);
        try {
            const res = await fetch(`${API_BASE}/api/upload`, { method: 'POST', body: formData });
            if (res.ok) {
                const data = await res.json();
                if (data.paths && data.paths.length > 0) {
                    setInspectFile({ path: data.paths[0], name: getFilenameFromPath(data.paths[0]) });
                    writeToConsole(`✅ Fichier d'inspection importé.`, 'success');
                }
            }
        } catch (err) {
            writeToConsole(`❌ Erreur d'import d'inspection : ${err.message}`, 'error');
        }
    }

    function setInspectFile(fileObj) {
        state.selectedInspectFile = fileObj;
        inspectFilenameText.textContent = fileObj.name;
        inspectFilenameText.title = fileObj.path;
        selectedInspectFileEl.style.display = 'flex';
    }

    btnClearInspect.addEventListener('click', () => {
        state.selectedInspectFile = null;
        selectedInspectFileEl.style.display = 'none';
        inspectResultsSection.style.display = 'none';
    });

    btnInspect.addEventListener('click', async () => {
        if (!state.selectedInspectFile) {
            alert('Veuillez d\'abord sélectionner une vidéo ou une photo à inspecter.');
            return;
        }

        btnInspect.disabled = true;
        inspectResultsSection.style.display = 'block';
        inspectReportOutput.innerHTML = '<div class="console-line system">Analyse forensic en cours...</div>';

        try {
            const res = await fetch(`${API_BASE}/api/check-metadata`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ file_path: state.selectedInspectFile.path })
            });

            if (!res.ok) {
                const errData = await res.json();
                throw new Error(errData.detail || 'Erreur d\'analyse.');
            }

            const data = await res.json();
            renderInspectReport(data.report);

        } catch (err) {
            inspectReportOutput.innerHTML = `<div class="console-line error">❌ Échec de l'analyse : ${err.message}</div>`;
        } finally {
            btnInspect.disabled = false;
        }
    });

    function renderInspectReport(reportText) {
        inspectReportOutput.innerHTML = '';
        const lines = reportText.split('\n');
        
        lines.forEach(line => {
            const lineEl = document.createElement('div');
            lineEl.className = 'console-line';
            lineEl.textContent = line;
            
            if (line.includes('✅')) {
                lineEl.className += ' success';
            } else if (line.includes('❌')) {
                lineEl.className += ' error';
            } else if (line.includes('⚠️') || line.includes('⚠')) {
                lineEl.className += ' warning';
            } else if (line.includes('GLOBAL KEYS') || line.includes('TRACK KEYS') || line.includes('STRUCTURE') || line.includes('VALIDATION') || line.startsWith('═')) {
                lineEl.className += ' header';
            } else {
                lineEl.className += ' info';
            }
            
            inspectReportOutput.appendChild(lineEl);
        });
    }

    // Launch UI init
    init();
});
