/*
gui.js - Cat Detection Web GUI JavaScript (v2)
===============================================
Client-side logic for the detection interface.
Extracted from the original monolithic GUI.py for modular frontend.
*/

// Confidence slider
const confSlider = document.getElementById('confidence');
const confValue = document.getElementById('confValue');
if (confSlider && confValue) {
    confSlider.addEventListener('input', () => {
        confValue.textContent = parseFloat(confSlider.value).toFixed(2);
    });
}

// IoU slider
const iouSlider = document.getElementById('iou');
const iouValue = document.getElementById('iouValue');
if (iouSlider && iouValue) {
    iouSlider.addEventListener('input', () => {
        iouValue.textContent = parseFloat(iouSlider.value).toFixed(2);
    });
}

// Clear test image when file chosen
const imageFile = document.getElementById('imageFile');
const testSelect = document.getElementById('testImageSelect');
if (imageFile && testSelect) {
    imageFile.addEventListener('change', function() {
        if (this.files.length > 0) {
            testSelect.value = '';
        }
    });

    testSelect.addEventListener('change', function() {
        if (this.value) {
            imageFile.value = '';
        }
    });
}

async function runDetection() {
    const fileInput = document.getElementById('imageFile');
    const confidence = parseFloat(document.getElementById('confidence').value);
    const iou = parseFloat(document.getElementById('iou').value);
    const softNms = document.getElementById('softNms').checked;
    const distanceAware = document.getElementById('distanceAware').checked;
    const tta = document.getElementById('tta').checked;
    const refine = document.getElementById('refine').checked;
    const detectBtn = document.getElementById('detectBtn');
    const spinner = document.getElementById('spinner');
    const errorMsg = document.getElementById('errorMsg');

    // Validate input
    if (!fileInput.files.length && !testSelect.value) {
        showError('Please select an image file or choose a test dataset image.');
        return;
    }

    // UI: show loading
    detectBtn.disabled = true;
    spinner.classList.add('active');
    errorMsg.style.display = 'none';
    document.getElementById('statsGrid').style.display = 'none';
    document.getElementById('detectionDetails').style.display = 'none';
    document.getElementById('pipelineIndicator').style.display = 'none';

    // Build form data
    const formData = new FormData();
    if (fileInput.files.length > 0) {
        formData.append('image_file', fileInput.files[0]);
    } else {
        formData.append('test_image', testSelect.value);
    }
    formData.append('confidence', confidence);
    formData.append('iou', iou);
    formData.append('soft_nms', softNms);
    formData.append('distance_aware', distanceAware);
    formData.append('tta', tta);
    formData.append('refine', refine);

    try {
        const response = await fetch('/detect', {
            method: 'POST',
            body: formData,
        });

        const data = await response.json();

        if (!response.ok || data.error) {
            showError(data.error || 'Detection failed');
            return;
        }

        displayResults(data);

    } catch (err) {
        showError('Network error: ' + err.message);
    } finally {
        detectBtn.disabled = false;
        spinner.classList.remove('active');
    }
}

function displayResults(data) {
    // Original image
    document.getElementById('originalContainer').innerHTML =
        `<img src="data:image/jpeg;base64,${data.original}" alt="Original">`;

    // Annotated image
    document.getElementById('annotatedContainer').innerHTML =
        `<img src="data:image/jpeg;base64,${data.annotated}" alt="Detection Result">`;

    // Pipeline indicator
    const pipeline = data.pipeline;
    document.getElementById('pipelineIndicator').style.display = 'flex';
    document.getElementById('chipSoftNms').className =
        'pipeline-chip ' + (pipeline.soft_nms ? 'active' : 'inactive');
    document.getElementById('chipDistance').className =
        'pipeline-chip ' + (pipeline.distance_aware ? 'active' : 'inactive');
    document.getElementById('chipTta').className =
        'pipeline-chip ' + (pipeline.tta ? 'active' : 'inactive');
    document.getElementById('chipRefine').className =
        'pipeline-chip ' + (pipeline.refine ? 'active' : 'inactive');

    // Stats
    const mode = data.detection_mode;
    document.getElementById('statsGrid').style.display = 'grid';

    const statCount = document.getElementById('statCount');
    statCount.className = 'stat-card' + (data.cat_count > 0 ? ' success' : '');
    statCount.querySelector('.stat-value').textContent = data.cat_count;

    const statMode = document.getElementById('statMode');
    if (data.cat_count === 1) statMode.className = 'stat-card success';
    else if (data.cat_count > 1) statMode.className = 'stat-card success';
    else statMode.className = 'stat-card';
    statMode.querySelector('.stat-value').textContent =
        mode.mode === 'single' ? 'Single' :
        mode.mode === 'multi' ? 'Multi' : 'None';

    const statComplexity = document.getElementById('statComplexity');
    statComplexity.className = 'stat-card' +
        (mode.scene_complexity === 'complex' ? ' warning' : '');
    statComplexity.querySelector('.stat-value').textContent =
        mode.scene_complexity === 'complex' ? 'Complex' :
        mode.scene_complexity === 'moderate' ? 'Moderate' : 'Simple';

    const statSmall = document.getElementById('statSmall');
    statSmall.className = 'stat-card' + (mode.has_small_target ? ' warning' : '');
    statSmall.querySelector('.stat-value').textContent = mode.has_small_target ? 'Yes' : '0';

    // Pipeline stats
    const statPipeline = document.getElementById('statPipeline');
    let pipeLabel = [];
    if (pipeline.soft_nms) pipeLabel.push('SNMS');
    if (pipeline.distance_aware) pipeLabel.push('Dist');
    if (pipeline.tta) pipeLabel.push('TTA');
    if (pipeline.refine) pipeLabel.push('Ref');
    statPipeline.querySelector('.stat-value').textContent = pipeLabel.join('+') || 'Std';

    // Detection details
    if (data.detections && data.detections.length > 0) {
        document.getElementById('detectionDetails').style.display = 'block';
        const list = document.getElementById('detectionList');
        list.innerHTML = data.detections.map(d => {
            let badges = '';
            if (d.is_small) badges += '<span class="small-badge">SMALL</span>';
            if (d.from_refinement) badges += '<span class="refined-badge">REFINED</span>';
            if (d.from_tta) badges += '<span class="tta-badge">TTA</span>';
            return `
            <div class="detection-item" style="border-left-color: ${d.color_hex};">
                <div class="dot" style="background: ${d.color_hex};"></div>
                <div class="info">
                    <div class="cat-id">Cat #${d.id} — Confidence: ${(d.confidence * 100).toFixed(1)}%</div>
                    <div class="meta">
                        Box: ${d.bbox_size} | Area: ${d.area_percent}%
                        ${badges}
                    </div>
                </div>
            </div>
        `}).join('');
    } else {
        document.getElementById('detectionDetails').style.display = 'none';
    }

    // Show saved notification
    if (data.saved_path) {
        showSavedToast(data.saved_path);
    }
}

function showSavedToast(savedPath) {
    let toast = document.getElementById('savedToast');
    if (!toast) {
        toast = document.createElement('div');
        toast.id = 'savedToast';
        toast.style.cssText = `
            position: fixed; bottom: 24px; right: 24px;
            background: rgba(86,171,47,0.95); color: white;
            padding: 12px 20px; border-radius: 12px;
            font-size: 0.9em; font-weight: 600;
            box-shadow: 0 4px 20px rgba(0,0,0,0.4);
            z-index: 9999; transition: opacity 0.5s;
            max-width: 400px; word-break: break-all;
        `;
        document.body.appendChild(toast);
    }
    toast.textContent = 'Saved: ' + savedPath;
    toast.style.opacity = '1';
    setTimeout(() => { toast.style.opacity = '0'; }, 4000);
}

function showError(message) {
    const errorMsg = document.getElementById('errorMsg');
    errorMsg.textContent = 'Error: ' + message;
    errorMsg.style.display = 'block';
}

// Keyboard shortcut: Enter to detect
document.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && e.target.tagName !== 'TEXTAREA') {
        e.preventDefault();
        runDetection();
    }
});
