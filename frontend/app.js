/**
 * Voice Assistant Command Understanding System - Frontend Application
 * 
 * This module handles all frontend logic including API communication,
 * UI updates, voice input, and real-time visualization.
 */

// ============================================================================
// Configuration
// ============================================================================

const API_BASE_URL = 'http://localhost:8000';

// ============================================================================
// State Management
// ============================================================================

const state = {
    isProcessing: false,
    isRecording: false,
    recognition: null,
    currentResult: null
};

// ============================================================================
// DOM Elements
// ============================================================================

const elements = {
    commandInput: document.getElementById('commandInput'),
    processBtn: document.getElementById('processBtn'),
    voiceBtn: document.getElementById('voiceBtn'),
    resultsSection: document.getElementById('resultsSection'),
    clearResultBtn: document.getElementById('clearResultBtn'),
    intentBadge: document.getElementById('intentBadge'),
    confidenceScore: document.getElementById('confidenceScore'),
    normalizedText: document.getElementById('normalizedText'),
    slotsContainer: document.getElementById('slotsContainer'),
    actionResult: document.getElementById('actionResult'),
    actionResultGroup: document.getElementById('actionResultGroup'),
    processingTime: document.getElementById('processingTime'),
    statusIndicator: document.getElementById('statusIndicator'),
    loadingOverlay: document.getElementById('loadingOverlay'),
    toastContainer: document.getElementById('toastContainer'),
    historyList: document.getElementById('historyList'),
    clearHistoryBtn: document.getElementById('clearHistoryBtn'),
    totalCommands: document.getElementById('totalCommands'),
    successRate: document.getElementById('successRate'),
    avgTime: document.getElementById('avgTime'),
    uptime: document.getElementById('uptime'),
    distributionBars: document.getElementById('distributionBars'),
    refreshStatsBtn: document.getElementById('refreshStatsBtn'),
    intentsGrid: document.getElementById('intentsGrid')
};

// ============================================================================
// API Functions
// ============================================================================

async function apiRequest(endpoint, options = {}) {
    try {
        const response = await fetch(`${API_BASE_URL}${endpoint}`, {
            headers: {
                'Content-Type': 'application/json',
                ...options.headers
            },
            ...options
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.message || 'API request failed');
        }

        return await response.json();
    } catch (error) {
        console.error('API Error:', error);
        throw error;
    }
}

async function processCommand(text) {
    return await apiRequest('/process_command', {
        method: 'POST',
        body: JSON.stringify({ text })
    });
}

async function getStatistics() {
    return await apiRequest('/statistics');
}

async function getIntents() {
    return await apiRequest('/intents');
}

async function getHistory(limit = 10) {
    return await apiRequest(`/history?limit=${limit}`);
}

async function clearHistory() {
    return await apiRequest('/history', { method: 'DELETE' });
}

async function checkHealth() {
    return await apiRequest('/health');
}

// ============================================================================
// UI Update Functions
// ============================================================================

function showLoading(show = true) {
    elements.loadingOverlay.style.display = show ? 'flex' : 'none';
    state.isProcessing = show;
    elements.processBtn.disabled = show;
}

function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;
    
    elements.toastContainer.appendChild(toast);
    
    setTimeout(() => {
        toast.style.animation = 'slideOut 0.3s ease';
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}

function updateStatusIndicator(connected = true) {
    const dot = elements.statusIndicator.querySelector('.status-dot');
    const text = elements.statusIndicator.querySelector('.status-text');
    
    if (connected) {
        dot.classList.remove('disconnected');
        text.textContent = 'Connected';
    } else {
        dot.classList.add('disconnected');
        text.textContent = 'Disconnected';
    }
}

function displayResult(result) {
    state.currentResult = result;
    
    // Show results section
    elements.resultsSection.style.display = 'block';
    
    // Update intent
    elements.intentBadge.textContent = result.intent;
    elements.intentBadge.style.background = getIntentColor(result.intent);
    
    // Update confidence
    const confidencePercent = Math.round(result.confidence * 100);
    elements.confidenceScore.textContent = `${confidencePercent}%`;
    elements.confidenceScore.style.color = getConfidenceColor(result.confidence);
    
    // Update normalized text
    elements.normalizedText.textContent = result.normalized_text;
    
    // Update slots
    displaySlots(result.slots);
    
    // Update action result
    if (result.action_result) {
        displayActionResult(result.action_result);
    } else {
        elements.actionResultGroup.style.display = 'none';
    }
    
    // Update processing time
    if (result.processing_time) {
        elements.processingTime.textContent = `${(result.processing_time * 1000).toFixed(2)}ms`;
    }
    
    // Scroll to results
    elements.resultsSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function displaySlots(slots) {
    if (!slots || Object.keys(slots).length === 0) {
        elements.slotsContainer.innerHTML = '<p class="empty-state">No slots extracted</p>';
        return;
    }
    
    elements.slotsContainer.innerHTML = '';
    
    for (const [key, value] of Object.entries(slots)) {
        if (value !== null && value !== undefined) {
            const slotItem = document.createElement('div');
            slotItem.className = 'slot-item';
            slotItem.innerHTML = `
                <div class="slot-name">${key}</div>
                <div class="slot-value">${value}</div>
            `;
            elements.slotsContainer.appendChild(slotItem);
        }
    }
}

function displayActionResult(actionResult) {
    elements.actionResultGroup.style.display = 'block';
    
    const isError = actionResult.status === 'failed' || actionResult.status === 'invalid_command';
    elements.actionResult.className = `action-result ${isError ? 'error' : ''}`;
    
    let html = `<strong>Status:</strong> ${actionResult.status}<br>`;
    
    if (actionResult.data && actionResult.data.message) {
        html += `<strong>Message:</strong> ${actionResult.data.message}<br>`;
    }
    
    if (actionResult.error_message) {
        html += `<strong>Error:</strong> ${actionResult.error_message}<br>`;
    }
    
    if (actionResult.data) {
        const dataKeys = Object.keys(actionResult.data).filter(k => k !== 'message');
        if (dataKeys.length > 0) {
            html += '<br><strong>Details:</strong><br>';
            dataKeys.forEach(key => {
                html += `• ${key}: ${JSON.stringify(actionResult.data[key])}<br>`;
            });
        }
    }
    
    elements.actionResult.innerHTML = html;
}

function updateStatistics(stats) {
    elements.totalCommands.textContent = stats.total_commands;
    elements.successRate.textContent = `${stats.success_rate.toFixed(1)}%`;
    elements.avgTime.textContent = `${(stats.average_execution_time * 1000).toFixed(0)}ms`;
    elements.uptime.textContent = stats.uptime || '-';
    
    // Update intent distribution
    updateIntentDistribution(stats.by_intent, stats.total_commands);
}

function updateIntentDistribution(byIntent, total) {
    if (!byIntent || Object.keys(byIntent).length === 0) {
        elements.distributionBars.innerHTML = '<p class="empty-state">No data yet</p>';
        return;
    }
    
    elements.distributionBars.innerHTML = '';
    
    for (const [intent, count] of Object.entries(byIntent)) {
        const percentage = total > 0 ? (count / total) * 100 : 0;
        
        const barDiv = document.createElement('div');
        barDiv.className = 'distribution-bar';
        barDiv.innerHTML = `
            <div class="bar-label">${intent}</div>
            <div class="bar-track">
                <div class="bar-fill" style="width: ${percentage}%">
                    <span class="bar-count">${count}</span>
                </div>
            </div>
        `;
        
        elements.distributionBars.appendChild(barDiv);
    }
}

function updateHistory(history) {
    if (!history || history.length === 0) {
        elements.historyList.innerHTML = '<p class="empty-state">No commands processed yet</p>';
        return;
    }
    
    elements.historyList.innerHTML = '';
    
    // Show most recent first
    history.reverse().forEach(item => {
        const historyItem = document.createElement('div');
        historyItem.className = `history-item ${item.status}`;
        
        const time = new Date(item.timestamp).toLocaleTimeString();
        
        historyItem.innerHTML = `
            <div class="history-header">
                <span class="history-intent">${item.intent}</span>
                <span class="history-time">${time}</span>
            </div>
            <div class="history-text">"${item.raw_text}"</div>
        `;
        
        elements.historyList.appendChild(historyItem);
    });
}

function displayIntents(intentsData) {
    if (!intentsData || !intentsData.intents) {
        elements.intentsGrid.innerHTML = '<p class="empty-state">No intents available</p>';
        return;
    }
    
    elements.intentsGrid.innerHTML = '';
    
    intentsData.intents.forEach(intent => {
        const intentCard = document.createElement('div');
        intentCard.className = 'intent-card';
        
        let slotsHtml = '';
        if (intent.required_slots.length > 0 || intent.optional_slots.length > 0) {
            slotsHtml = '<div class="intent-slots"><div class="slots-title">Slots:</div>';
            
            intent.required_slots.forEach(slot => {
                slotsHtml += `<span class="slot-tag required">${slot} (required)</span>`;
            });
            
            intent.optional_slots.forEach(slot => {
                slotsHtml += `<span class="slot-tag">${slot}</span>`;
            });
            
            slotsHtml += '</div>';
        }
        
        let examplesHtml = '';
        if (intent.example_commands && intent.example_commands.length > 0) {
            examplesHtml = '<div class="intent-examples"><div class="slots-title">Examples:</div>';
            intent.example_commands.slice(0, 3).forEach(example => {
                examplesHtml += `<div class="example-item">"${example}"</div>`;
            });
            examplesHtml += '</div>';
        }
        
        intentCard.innerHTML = `
            <div class="intent-card-header">
                <div class="intent-name">${intent.name}</div>
                <div class="intent-description">${intent.description}</div>
            </div>
            ${slotsHtml}
            ${examplesHtml}
        `;
        
        elements.intentsGrid.appendChild(intentCard);
    });
}

// ============================================================================
// Helper Functions
// ============================================================================

function getIntentColor(intent) {
    const colors = {
        'object_detect': 'linear-gradient(135deg, #3b82f6 0%, #2563eb 100%)',
        'read_text': 'linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%)',
        'call_contact': 'linear-gradient(135deg, #10b981 0%, #059669 100%)',
        'add_face': 'linear-gradient(135deg, #f59e0b 0%, #d97706 100%)',
        'unknown': 'linear-gradient(135deg, #6b7280 0%, #4b5563 100%)'
    };
    return colors[intent] || colors['unknown'];
}

function getConfidenceColor(confidence) {
    if (confidence >= 0.8) return '#10b981';
    if (confidence >= 0.6) return '#f59e0b';
    return '#ef4444';
}

// ============================================================================
// Voice Input (Web Speech API)
// ============================================================================

function initVoiceRecognition() {
    if (!('webkitSpeechRecognition' in window) && !('SpeechRecognition' in window)) {
        console.warn('Speech recognition not supported');
        elements.voiceBtn.disabled = true;
        elements.voiceBtn.title = 'Speech recognition not supported in this browser';
        return;
    }
    
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    state.recognition = new SpeechRecognition();
    
    state.recognition.continuous = false;
    state.recognition.interimResults = false;
    state.recognition.lang = 'en-US';
    
    state.recognition.onstart = () => {
        state.isRecording = true;
        elements.voiceBtn.textContent = 'Listening...';
        elements.voiceBtn.style.background = 'var(--color-error)';
    };
    
    state.recognition.onresult = (event) => {
        const transcript = event.results[0][0].transcript;
        elements.commandInput.value = transcript;
        showToast('Voice input captured', 'success');
    };
    
    state.recognition.onerror = (event) => {
        console.error('Speech recognition error:', event.error);
        showToast(`Voice input error: ${event.error}`, 'error');
    };
    
    state.recognition.onend = () => {
        state.isRecording = false;
        elements.voiceBtn.innerHTML = `
            <svg class="btn-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor">
                <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"></path>
                <path d="M19 10v2a7 7 0 0 1-14 0v-2"></path>
            </svg>
            Voice Input
        `;
        elements.voiceBtn.style.background = '';
    };
}

// ============================================================================
// Event Handlers
// ============================================================================

async function handleProcessCommand() {
    const text = elements.commandInput.value.trim();
    
    if (!text) {
        showToast('Please enter a command', 'error');
        return;
    }
    
    showLoading(true);
    
    try {
        const result = await processCommand(text);
        displayResult(result);
        
        if (result.is_valid) {
            showToast('Command processed successfully', 'success');
        } else {
            showToast(result.error_message || 'Command could not be processed', 'error');
        }
        
        // Refresh statistics and history
        await refreshData();
        
    } catch (error) {
        showToast(`Error: ${error.message}`, 'error');
    } finally {
        showLoading(false);
    }
}

function handleVoiceInput() {
    if (!state.recognition) {
        showToast('Voice input not available', 'error');
        return;
    }
    
    if (state.isRecording) {
        state.recognition.stop();
    } else {
        state.recognition.start();
    }
}

function handleClearResult() {
    elements.resultsSection.style.display = 'none';
    state.currentResult = null;
}

async function handleClearHistory() {
    if (!confirm('Are you sure you want to clear the command history?')) {
        return;
    }
    
    try {
        await clearHistory();
        updateHistory([]);
        await refreshStatistics();
        showToast('History cleared', 'success');
    } catch (error) {
        showToast(`Error clearing history: ${error.message}`, 'error');
    }
}

async function refreshStatistics() {
    try {
        const stats = await getStatistics();
        updateStatistics(stats);
    } catch (error) {
        console.error('Error refreshing statistics:', error);
    }
}

async function refreshHistory() {
    try {
        const historyData = await getHistory(10);
        updateHistory(historyData.history);
    } catch (error) {
        console.error('Error refreshing history:', error);
    }
}

async function refreshData() {
    await Promise.all([
        refreshStatistics(),
        refreshHistory()
    ]);
}

async function loadIntents() {
    try {
        const intentsData = await getIntents();
        displayIntents(intentsData);
    } catch (error) {
        console.error('Error loading intents:', error);
        elements.intentsGrid.innerHTML = '<p class="empty-state">Error loading intents</p>';
    }
}

async function checkConnection() {
    try {
        await checkHealth();
        updateStatusIndicator(true);
        return true;
    } catch (error) {
        updateStatusIndicator(false);
        return false;
    }
}

// ============================================================================
// Event Listeners
// ============================================================================

elements.processBtn.addEventListener('click', handleProcessCommand);
elements.voiceBtn.addEventListener('click', handleVoiceInput);
elements.clearResultBtn.addEventListener('click', handleClearResult);
elements.clearHistoryBtn.addEventListener('click', handleClearHistory);
elements.refreshStatsBtn.addEventListener('click', refreshData);

// Enter key to process command
elements.commandInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && e.ctrlKey) {
        handleProcessCommand();
    }
});

// Quick example chips
document.querySelectorAll('.example-chip').forEach(chip => {
    chip.addEventListener('click', () => {
        elements.commandInput.value = chip.dataset.command;
        elements.commandInput.focus();
    });
});

// ============================================================================
// Initialization
// ============================================================================

async function initialize() {
    console.log('Initializing Voice Assistant UI...');
    
    // Check connection
    const connected = await checkConnection();
    
    if (!connected) {
        showToast('Cannot connect to backend server. Please start the server.', 'error');
        return;
    }
    
    // Initialize voice recognition
    initVoiceRecognition();
    
    // Load initial data
    await Promise.all([
        loadIntents(),
        refreshStatistics(),
        refreshHistory()
    ]);
    
    // Set up periodic refresh
    setInterval(refreshStatistics, 10000); // Refresh stats every 10 seconds
    
    showToast('System ready', 'success');
    console.log('Initialization complete!');
}

// Start the application when DOM is ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initialize);
} else {
    initialize();
}
