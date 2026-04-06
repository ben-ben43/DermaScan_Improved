let selectedFile = null;
let probChart = null;

const dropArea = document.getElementById('drop-area');

// Prevent any drag and drop entirely
['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
    document.addEventListener(eventName, (e) => e.preventDefault(), false);
});


function handleFiles(files) {
    if (files.length > 0) {
        selectedFile = files[0];
        
        // Show Preview
        let reader = new FileReader();
        reader.readAsDataURL(selectedFile);
        reader.onloadend = function() {
            let img = document.getElementById('image-preview');
            img.src = reader.result;
            document.getElementById('preview-container').classList.remove('hidden');
            
            // Hide standard file input form
            document.querySelector('.upload-form').classList.add('hidden');
            
            // Hide previous results
            document.getElementById('result-section').classList.add('hidden');
        }
    }
}

function clearImage() {
    selectedFile = null;
    document.getElementById('fileElem').value = ""; // Reset file input
    document.getElementById('image-preview').src = "";
    document.getElementById('preview-container').classList.add('hidden');
    
    // Show standard upload form
    document.querySelector('.upload-form').classList.remove('hidden');
    
    // Hide results
    document.getElementById('result-section').classList.add('hidden');
}

// --- Clipboard Paste Handling ---
window.addEventListener('paste', handlePaste, false);

function handlePaste(e) {
    if (e.clipboardData && e.clipboardData.files && e.clipboardData.files.length > 0) {
        if (e.clipboardData.files[0].type.startsWith('image/')) {
            handleFiles(e.clipboardData.files);
        }
    }
}

// --- File Handling ---
function handleFiles(files) {
    if (files.length > 0) {
        selectedFile = files[0];
        
        // Show Preview
        let reader = new FileReader();
        reader.readAsDataURL(selectedFile);
        reader.onloadend = function() {
            let img = document.getElementById('image-preview');
            img.src = reader.result;
            document.getElementById('preview-container').classList.remove('hidden');
            
            // Hide standard file input label text to clean up UI
            dropArea.querySelector('p').classList.add('hidden');
            
            // Show predict and clear buttons
            document.getElementById('predict-btn').classList.remove('hidden');
            document.getElementById('clear-btn').classList.remove('hidden');
            
            // Hide previous results
            document.getElementById('result-section').classList.add('hidden');
        }
    }
}

function clearImage() {
    selectedFile = null;
    document.getElementById('fileElem').value = ""; // Reset file input
    document.getElementById('image-preview').src = "";
    document.getElementById('preview-container').classList.add('hidden');
    
    // Show standard drop text
    dropArea.querySelector('p').classList.remove('hidden');
    
    // Hide buttons and results
    document.getElementById('predict-btn').classList.add('hidden');
    document.getElementById('clear-btn').classList.add('hidden');
    document.getElementById('result-section').classList.add('hidden');
}

// --- API Request ---
async function uploadImage() {
    if (!selectedFile) return;

    let formData = new FormData();
    formData.append('file', selectedFile);

    // Update UI Loading State
    document.getElementById('predict-btn').classList.add('hidden');
    document.getElementById('loader').classList.remove('hidden');

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const data = await response.json();
        
        if (data.error) {
            alert("Error: " + data.error);
        } else {
            displayResults(data);
        }
    } catch (e) {
        console.error("Prediction failed:", e);
        alert("An error occurred during prediction.");
    } finally {
        document.getElementById('predict-btn').classList.remove('hidden');
        document.getElementById('loader').classList.add('hidden');
    }
}

// --- Result Rendering ---
function displayResults(data) {
    const resultSection = document.getElementById('result-section');
    resultSection.classList.remove('hidden');

    // Update Text Metrics
    const predictionText = document.getElementById('prediction');
    predictionText.innerHTML = `Identified Risk: <br><strong>${data.prediction}</strong> 
                                <br><span style="font-size:1rem;font-weight:400;color:var(--text-secondary)">
                                Confidence: ${(data.confidence * 100).toFixed(1)}%</span>`;
    
    // Set text color based on risk level
    if (data.risk_color) {
        predictionText.style.color = data.risk_color;
    }

    // Update Chart
    renderChart(data.all_probabilities);
    
    // Smooth scroll to results on mobile
    if (window.innerWidth < 768) {
        resultSection.scrollIntoView({ behavior: 'smooth' });
    }
}

function renderChart(probabilities) {
    const ctx = document.getElementById('confidenceChart').getContext('2d');
    
    // Sort probabilities descending
    let sortedProbs = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);
    let labels = sortedProbs.map(item => item[0]);
    let data = sortedProbs.map(item => (item[1] * 100).toFixed(1));
    
    // Assign colors based on risk mapping
    let borderColors = [];
    let bgColors = [];
    
    labels.forEach(label => {
        if (label === 'Cancer') {
            borderColors.push('#dc3545'); // Red
            bgColors.push('rgba(220, 53, 69, 0.7)');
        } else if (label === 'Potential Cancer') {
            borderColors.push('#ffc107'); // Yellow
            bgColors.push('rgba(255, 193, 7, 0.7)');
        } else {
            borderColors.push('#28a745'); // Green
            bgColors.push('rgba(40, 167, 69, 0.7)');
        }
    });

    if (probChart) {
        probChart.destroy();
    }

    probChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Confidence (%)',
                data: data,
                backgroundColor: bgColors,
                borderColor: borderColors,
                borderWidth: 1,
                borderRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            return context.raw + '%';
                        }
                    }
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    grid: { color: 'rgba(0,0,0,0.05)' }
                },
                x: {
                    grid: { display: false }
                }
            }
        }
    });
}
