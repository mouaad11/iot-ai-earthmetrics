// ============================================================================
// SPLADE-IoT Dashboard - Main JavaScript
// ============================================================================

const API_BASE_URL = 'http://127.0.0.1:8000';

// Global variables for live data
let liveDataInterval = null;
let temperatureChart = null;
let humidityChart = null;
let luminosityChart = null;

// Initialize on page load
document.addEventListener('DOMContentLoaded', () => {
    initializeTabs();
    checkAPIHealth();
    initializeLiveCharts();
    checkFirebaseStatus();
    setInterval(checkAPIHealth, 30000); // Check every 30 seconds
    
    // Setup auto-refresh toggle
    const autoRefreshCheckbox = document.getElementById('autoRefresh');
    if (autoRefreshCheckbox) {
        autoRefreshCheckbox.addEventListener('change', (e) => {
            if (e.target.checked) {
                startLiveDataUpdates();
            } else {
                stopLiveDataUpdates();
            }
        });
        
        // Start auto-refresh if enabled
        if (autoRefreshCheckbox.checked) {
            startLiveDataUpdates();
        }
    }
});

// ============================================================================
// Tab Navigation
// ============================================================================

function initializeTabs() {
    const tabButtons = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    // Set default active tab to "live"
    const defaultTab = 'live';
    const defaultButton = document.querySelector(`[data-tab="${defaultTab}"]`);
    const defaultContent = document.getElementById(defaultTab);
    if (defaultButton && defaultContent) {
        defaultButton.classList.add('active');
        defaultContent.classList.add('active');
    }

    tabButtons.forEach(button => {
        button.addEventListener('click', () => {
            const targetTab = button.getAttribute('data-tab');

            // Remove active class from all tabs and contents
            tabButtons.forEach(btn => btn.classList.remove('active'));
            tabContents.forEach(content => content.classList.remove('active'));

            // Add active class to clicked tab and corresponding content
            button.classList.add('active');
            document.getElementById(targetTab).classList.add('active');

            // Refresh live data if switching to it
            if (targetTab === 'live') {
                // Check if auto-refresh is enabled
                const autoRefresh = document.getElementById('autoRefresh');
                if (autoRefresh && autoRefresh.checked) {
                    refreshLiveData();
                } else {
                    // Still refresh once when switching to tab
                    refreshLiveData();
                }
            }
        });
    });
}

// ============================================================================
// API Health Check
// ============================================================================

async function checkAPIHealth() {
    try {
        const response = await fetch(`${API_BASE_URL}/health`);
        const data = await response.json();

        const statusIndicator = document.getElementById('apiStatus');
        const statusDot = statusIndicator.querySelector('.status-dot');
        const statusText = statusIndicator.querySelector('.status-text');

        if (data.status === 'healthy' && data.models_loaded) {
            statusDot.classList.add('online');
            statusText.textContent = 'Online';
        } else {
            statusDot.classList.remove('online');
            statusText.textContent = 'Initializing...';
        }
    } catch (error) {
        const statusIndicator = document.getElementById('apiStatus');
        const statusDot = statusIndicator.querySelector('.status-dot');
        const statusText = statusIndicator.querySelector('.status-text');
        statusDot.classList.remove('online');
        statusText.textContent = 'Offline';
    }
}



// ============================================================================
// Prediction Functions
// ============================================================================

function loadSampleData() {
    const sampleData = {
        documents: []
    };

    const now = Math.floor(Date.now() / 1000);
    for (let i = 0; i < 60; i++) {
        sampleData.documents.push({
            temperature: 22.0 + Math.random() * 2 - 1,
            humidite: 60.0 + Math.random() * 4 - 2,
            luminosite: 200.0 + Math.random() * 20 - 10,
            timestamp: now - (60 - i) * 60
        });
    }

    document.getElementById('dataInput').value = JSON.stringify(sampleData, null, 2);
}

function handleFileUpload(event) {
    const file = event.target.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (e) => {
        try {
            const data = JSON.parse(e.target.result);
            document.getElementById('dataInput').value = JSON.stringify(data, null, 2);
        } catch (error) {
            alert('Invalid JSON file');
        }
    };
    reader.readAsText(file);
}

async function validateData() {
    const input = document.getElementById('dataInput').value;
    
    try {
        const data = JSON.parse(input);
        
        const response = await fetch(`${API_BASE_URL}/validate`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(data)
        });

        const result = await response.json();
        
        if (result.ready_for_prediction) {
            alert('✅ Data is valid and ready for prediction!');
        } else {
            alert(`⚠️ Validation issues found:\n${result.validation.errors.join('\n')}`);
        }
    } catch (error) {
        alert('Invalid JSON format');
    }
}

async function predictAnomaly() {
    const input = document.getElementById('dataInput').value;
    const resultsContainer = document.getElementById('predictionResults');

    if (!input.trim()) {
        alert('Please enter data first');
        return;
    }

    try {
        const data = JSON.parse(input);
        
        // Show loading state
        resultsContainer.innerHTML = `
            <div class="empty-state">
                <i class="fas fa-spinner fa-spin"></i>
                <p>Processing prediction...</p>
            </div>
        `;

        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(data)
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Prediction failed');
        }

        const result = await response.json();
        displayPredictionResult(result);
    } catch (error) {
        resultsContainer.innerHTML = `
            <div class="prediction-result anomaly">
                <div class="result-header">
                    <div class="result-title anomaly">
                        <i class="fas fa-exclamation-triangle"></i>
                        Error
                    </div>
                </div>
                <div class="result-explanation">
                    ${error.message}
                </div>
            </div>
        `;
    }
}

function displayPredictionResult(result) {
    const resultsContainer = document.getElementById('predictionResults');
    const isAnomaly = result.is_anomaly;
    const confidenceClass = result.confidence < 0.5 ? 'low' : 
                           result.confidence < 0.75 ? 'medium' : 'high';

    const topFeaturesHTML = result.top_features.map(([name, value]) => `
        <div class="feature-item">
            <span>${name}</span>
            <span style="color: var(--primary-color); font-weight: 600;">${value.toFixed(4)}</span>
        </div>
    `).join('');

    resultsContainer.innerHTML = `
        <div class="prediction-result ${isAnomaly ? 'anomaly' : 'normal'}">
            <div class="result-header">
                <div class="result-title ${isAnomaly ? 'anomaly' : 'normal'}">
                    <i class="fas ${isAnomaly ? 'fa-exclamation-triangle' : 'fa-check-circle'}"></i>
                    ${isAnomaly ? 'Anomaly Detected' : 'Normal Operation'}
                </div>
                <div class="confidence-badge ${confidenceClass}">
                    Confidence: ${(result.confidence * 100).toFixed(1)}%
                </div>
            </div>
            
            <div class="result-metrics">
                <div class="metric-item">
                    <div class="metric-label">Reconstruction Error</div>
                    <div class="metric-value">${result.reconstruction_error.toFixed(6)}</div>
                </div>
                <div class="metric-item">
                    <div class="metric-label">Sparse Score</div>
                    <div class="metric-value">${result.sparse_anomaly_score.toFixed(4)}</div>
                </div>
                <div class="metric-item">
                    <div class="metric-label">Timestamp</div>
                    <div class="metric-value" style="font-size: 0.875rem;">${new Date(result.timestamp).toLocaleString()}</div>
                </div>
            </div>

            <div class="result-explanation">
                ${result.explanation}
            </div>

            <div class="top-features">
                <h4>Top Contributing Features:</h4>
                <div class="feature-list">
                    ${topFeaturesHTML}
                </div>
            </div>
        </div>
    `;
}

// ============================================================================
// Guide Section Toggle
// ============================================================================

function toggleSection(header) {
    const content = header.nextElementSibling;
    const isActive = content.classList.contains('active');

    // Close all sections
    document.querySelectorAll('.section-content').forEach(section => {
        section.classList.remove('active');
    });
    document.querySelectorAll('.section-header').forEach(h => {
        h.classList.remove('active');
    });

    // Toggle clicked section
    if (!isActive) {
        content.classList.add('active');
        header.classList.add('active');
    }
}

// Smooth scroll for TOC links
document.querySelectorAll('.toc-item').forEach(link => {
    link.addEventListener('click', (e) => {
        e.preventDefault();
        const targetId = link.getAttribute('href').substring(1);
        const targetSection = document.getElementById(targetId);
        if (targetSection) {
            const header = targetSection.querySelector('.section-header');
            if (header) {
                toggleSection(header);
                targetSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
        }
    });
});

// ============================================================================
// Live Data Functions
// ============================================================================

async function checkFirebaseStatus() {
    try {
        const response = await fetch(`${API_BASE_URL}/firebase/status`);
        const data = await response.json();
        
        const statusCard = document.getElementById('firebaseStatusCard');
        if (statusCard) {
            if (data.connected && !data.using_mock_data) {
                statusCard.className = 'firebase-status-card connected';
                statusCard.innerHTML = `
                    <div class="status-content">
                        <i class="fas fa-check-circle"></i>
                        <span>Firebase Connected</span>
                    </div>
                `;
            } else {
                statusCard.className = 'firebase-status-card disconnected';
                const icon = data.using_mock_data ? 'fa-database' : 'fa-times-circle';
                statusCard.innerHTML = `
                    <div class="status-content">
                        <i class="fas ${icon}"></i>
                        <span>${data.message || 'Using mock data'}</span>
                    </div>
                `;
            }
        }
    } catch (error) {
        console.error('Error checking Firebase status:', error);
    }
}

async function refreshLiveData() {
    try {
        // Use Promise.allSettled to ensure all requests complete even if some fail
        const [statsResponse, dataResponse, predictResponse] = await Promise.allSettled([
            fetch(`${API_BASE_URL}/firebase/statistics`).catch(() => null),
            fetch(`${API_BASE_URL}/firebase/data?limit=60`).catch(() => null),
            fetch(`${API_BASE_URL}/firebase/predict`, { method: 'POST' }).catch(() => null)
        ]);
        
        // Handle statistics
        if (statsResponse.status === 'fulfilled' && statsResponse.value && statsResponse.value.ok) {
            try {
                const stats = await statsResponse.value.json();
                updateLiveStats(stats);
            } catch (e) {
                console.warn('Error parsing statistics:', e);
            }
        }
        
        // Handle data
        if (dataResponse.status === 'fulfilled' && dataResponse.value && dataResponse.value.ok) {
            try {
                const dataResult = await dataResponse.value.json();
                updateLiveCharts(dataResult.data);
            } catch (e) {
                console.warn('Error parsing data:', e);
            }
        }
        
        // Handle prediction
        if (predictResponse.status === 'fulfilled' && predictResponse.value && predictResponse.value.ok) {
            try {
                const prediction = await predictResponse.value.json();
                displayLivePrediction(prediction);
            } catch (e) {
                console.warn('Error parsing prediction:', e);
            }
        }
        
        // Update last update time
        const lastUpdate = document.getElementById('lastUpdate');
        if (lastUpdate) {
            lastUpdate.textContent = `Last updated: ${new Date().toLocaleTimeString()}`;
        }
    } catch (error) {
        console.error('Error refreshing live data:', error);
        // Don't let errors prevent future refreshes
    }
}

function updateLiveStats(stats) {
    if (!stats || stats.total_readings === 0) return;
    
    // Update total readings
    const totalReadings = document.getElementById('totalReadings');
    if (totalReadings) {
        totalReadings.textContent = stats.total_readings.toLocaleString();
    }
    
    // Update averages
    if (stats.temperature) {
        const avgTemp = document.getElementById('avgTemperature');
        if (avgTemp) avgTemp.textContent = stats.temperature.avg.toFixed(1);
        
        const tempMin = document.getElementById('tempMin');
        const tempMax = document.getElementById('tempMax');
        const tempAvg = document.getElementById('tempAvg');
        if (tempMin) tempMin.textContent = stats.temperature.min.toFixed(1);
        if (tempMax) tempMax.textContent = stats.temperature.max.toFixed(1);
        if (tempAvg) tempAvg.textContent = stats.temperature.avg.toFixed(1);
    }
    
    if (stats.humidite) {
        const avgHumid = document.getElementById('avgHumidity');
        if (avgHumid) avgHumid.textContent = stats.humidite.avg.toFixed(1);
        
        const humidMin = document.getElementById('humidMin');
        const humidMax = document.getElementById('humidMax');
        const humidAvg = document.getElementById('humidAvg');
        if (humidMin) humidMin.textContent = stats.humidite.min.toFixed(1);
        if (humidMax) humidMax.textContent = stats.humidite.max.toFixed(1);
        if (humidAvg) humidAvg.textContent = stats.humidite.avg.toFixed(1);
    }
    
    if (stats.luminosite) {
        const avgLight = document.getElementById('avgLuminosity');
        if (avgLight) avgLight.textContent = stats.luminosite.avg.toFixed(0);
        
        const lightMin = document.getElementById('lightMin');
        const lightMax = document.getElementById('lightMax');
        const lightAvg = document.getElementById('lightAvg');
        if (lightMin) lightMin.textContent = stats.luminosite.min.toFixed(0);
        if (lightMax) lightMax.textContent = stats.luminosite.max.toFixed(0);
        if (lightAvg) lightAvg.textContent = stats.luminosite.avg.toFixed(0);
    }
}

function initializeLiveCharts() {
    // Temperature Chart
    const tempCtx = document.getElementById('temperatureChart');
    if (tempCtx) {
        temperatureChart = new Chart(tempCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [{
                    label: 'Temperature (°C)',
                    data: [],
                    borderColor: 'rgba(239, 68, 68, 1)',
                    backgroundColor: 'rgba(239, 68, 68, 0.1)',
                    tension: 0.4,
                    fill: true
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        labels: { color: '#cbd5e1' }
                    }
                },
                scales: {
                    y: {
                        ticks: { color: '#cbd5e1' },
                        grid: { color: 'rgba(51, 65, 85, 0.3)' }
                    },
                    x: {
                        ticks: { color: '#cbd5e1' },
                        grid: { color: 'rgba(51, 65, 85, 0.3)' }
                    }
                }
            }
        });
    }
    
    // Humidity Chart
    const humidCtx = document.getElementById('humidityChart');
    if (humidCtx) {
        humidityChart = new Chart(humidCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [{
                    label: 'Humidity (%)',
                    data: [],
                    borderColor: 'rgba(59, 130, 246, 1)',
                    backgroundColor: 'rgba(59, 130, 246, 0.1)',
                    tension: 0.4,
                    fill: true
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        labels: { color: '#cbd5e1' }
                    }
                },
                scales: {
                    y: {
                        ticks: { color: '#cbd5e1' },
                        grid: { color: 'rgba(51, 65, 85, 0.3)' }
                    },
                    x: {
                        ticks: { color: '#cbd5e1' },
                        grid: { color: 'rgba(51, 65, 85, 0.3)' }
                    }
                }
            }
        });
    }
    
    // Luminosity Chart
    const lightCtx = document.getElementById('luminosityChart');
    if (lightCtx) {
        luminosityChart = new Chart(lightCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [{
                    label: 'Luminosity (lux)',
                    data: [],
                    borderColor: 'rgba(245, 158, 11, 1)',
                    backgroundColor: 'rgba(245, 158, 11, 0.1)',
                    tension: 0.4,
                    fill: true
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        labels: { color: '#cbd5e1' }
                    }
                },
                scales: {
                    y: {
                        ticks: { color: '#cbd5e1' },
                        grid: { color: 'rgba(51, 65, 85, 0.3)' }
                    },
                    x: {
                        ticks: { color: '#cbd5e1' },
                        grid: { color: 'rgba(51, 65, 85, 0.3)' }
                    }
                }
            }
        });
    }
}

function updateLiveCharts(data) {
    if (!data || data.length === 0) return;
    
    // Prepare labels (timestamps) - handle both Unix seconds and milliseconds
    const labels = data.map((d, idx) => {
        if (d.timestamp) {
            try {
                // Handle both Unix timestamp (seconds) and milliseconds
                let timestamp = d.timestamp;
                if (typeof timestamp === 'number') {
                    // If timestamp is less than year 2001 in seconds, it's likely in seconds
                    timestamp = timestamp < 10000000000 ? timestamp * 1000 : timestamp;
                } else if (typeof timestamp === 'string') {
                    timestamp = new Date(timestamp).getTime();
                }
                
                const date = new Date(timestamp);
                if (!isNaN(date.getTime())) {
                    return date.toLocaleTimeString('en-US', { 
                        hour: '2-digit', 
                        minute: '2-digit',
                        second: '2-digit'
                    });
                }
            } catch (e) {
                console.warn('Error parsing timestamp:', d.timestamp, e);
            }
        }
        // Fallback to index if timestamp parsing fails
        return `Reading ${idx + 1}`;
    });
    
    // Update Temperature Chart
    if (temperatureChart) {
        temperatureChart.data.labels = labels;
        temperatureChart.data.datasets[0].data = data.map(d => d.temperature || 0);
        temperatureChart.update('none'); // 'none' for smooth animation
    }
    
    // Update Humidity Chart
    if (humidityChart) {
        humidityChart.data.labels = labels;
        humidityChart.data.datasets[0].data = data.map(d => d.humidite || 0);
        humidityChart.update('none');
    }
    
    // Update Luminosity Chart
    if (luminosityChart) {
        luminosityChart.data.labels = labels;
        luminosityChart.data.datasets[0].data = data.map(d => d.luminosite || 0);
        luminosityChart.update('none');
    }
}

function displayLivePrediction(result) {
    const container = document.getElementById('livePredictionResult');
    if (!container) return;
    
    const isAnomaly = result.is_anomaly;
    const confidenceClass = result.confidence < 0.5 ? 'low' : 
                           result.confidence < 0.75 ? 'medium' : 'high';
    
    // Format explanation with line breaks
    const explanationHTML = result.explanation ? 
        result.explanation.split('\n').map(line => 
            line.trim() ? `<p style="margin: 0.5rem 0;">${line}</p>` : ''
        ).join('') : '';
    
    // Build sensor readings display
    let sensorReadingsHTML = '';
    if (result.sensor_readings) {
        const sr = result.sensor_readings;
        sensorReadingsHTML = `
            <div class="sensor-readings-display">
                <h4><i class="fas fa-sensors"></i> Current Sensor Readings:</h4>
                <div class="readings-grid">
                    ${sr.temperature && sr.temperature.current !== null ? `
                        <div class="reading-item">
                            <span class="reading-label">Temperature:</span>
                            <span class="reading-value">${sr.temperature.current.toFixed(1)}°C</span>
                            <span class="reading-range">(avg: ${sr.temperature.avg.toFixed(1)}°C)</span>
                        </div>
                    ` : ''}
                    ${sr.humidite && sr.humidite.current !== null ? `
                        <div class="reading-item">
                            <span class="reading-label">Humidity:</span>
                            <span class="reading-value">${sr.humidite.current.toFixed(1)}%</span>
                            <span class="reading-range">(avg: ${sr.humidite.avg.toFixed(1)}%)</span>
                        </div>
                    ` : ''}
                    ${sr.luminosite && sr.luminosite.current !== null ? `
                        <div class="reading-item">
                            <span class="reading-label">Luminosity:</span>
                            <span class="reading-value">${sr.luminosite.current.toFixed(0)} lux</span>
                            <span class="reading-range">(avg: ${sr.luminosite.avg.toFixed(0)} lux)</span>
                        </div>
                    ` : ''}
                </div>
            </div>
        `;
    }
    
    // Build anomaly timestamps display
    let anomalyTimestampsHTML = '';
    if (isAnomaly && result.anomaly_timestamps && result.anomaly_timestamps.length > 0) {
        anomalyTimestampsHTML = `
            <div class="anomaly-timestamps">
                <h4><i class="fas fa-clock"></i> Anomalous Timestamps:</h4>
                <ul class="timestamp-list">
                    ${result.anomaly_timestamps.slice(0, 5).map(ts => `
                        <li>${ts}</li>
                    `).join('')}
                    ${result.anomaly_timestamps.length > 5 ? 
                        `<li><em>... and ${result.anomaly_timestamps.length - 5} more</em></li>` : ''}
                </ul>
            </div>
        `;
    }
    
    const topFeaturesHTML = result.top_features ? result.top_features.map(([name, value]) => `
        <div class="feature-item">
            <span>${name.replace('_', ' ')}</span>
            <span style="color: var(--primary-color); font-weight: 600;">${value.toFixed(4)}</span>
        </div>
    `).join('') : '';
    
    container.innerHTML = `
        <div class="prediction-result ${isAnomaly ? 'anomaly' : 'normal'}">
            <div class="result-header">
                <div class="result-title ${isAnomaly ? 'anomaly' : 'normal'}">
                    <i class="fas ${isAnomaly ? 'fa-exclamation-triangle' : 'fa-check-circle'}"></i>
                    ${isAnomaly ? 'Anomaly Detected' : 'Normal Operation'}
                </div>
                <div class="confidence-badge ${confidenceClass}">
                    ${(result.confidence * 100).toFixed(1)}%
                </div>
            </div>
            
            ${sensorReadingsHTML}
            
            <div class="result-explanation">
                ${explanationHTML}
            </div>
            
            ${anomalyTimestampsHTML}
            
            <div class="result-metrics">
                <div class="metric-item">
                    <div class="metric-label">Reconstruction Error</div>
                    <div class="metric-value">${result.reconstruction_error.toFixed(6)}</div>
                </div>
                <div class="metric-item">
                    <div class="metric-label">Sparse Score</div>
                    <div class="metric-value">${result.sparse_anomaly_score.toFixed(4)}</div>
                </div>
            </div>
            
            ${topFeaturesHTML ? `
                <div class="top-features">
                    <h4>Top Contributing Features:</h4>
                    <div class="feature-list">
                        ${topFeaturesHTML}
                    </div>
                </div>
            ` : ''}
        </div>
    `;
}

function startLiveDataUpdates() {
    if (liveDataInterval) {
        clearInterval(liveDataInterval);
    }
    
    // Refresh immediately
    refreshLiveData();
    
    // Then refresh every 30 seconds
    liveDataInterval = setInterval(() => {
        refreshLiveData();
    }, 30000);
}

function stopLiveDataUpdates() {
    if (liveDataInterval) {
        clearInterval(liveDataInterval);
        liveDataInterval = null;
    }
}

