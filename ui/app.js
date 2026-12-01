const trainingReportUrl = '../reports/training_report.json';
const evaluationReportUrl = '../reports/evaluation_report.json';
const shapReportUrl = '../reports/shap_report.json';

const metricLabels = {
  precision: 'Precision',
  recall: 'Recall',
  f1_score: 'F1-score',
  roc_auc: 'ROC-AUC',
  train_loss: 'Train loss',
  val_loss: 'Validation loss',
  threshold: 'Threshold',
  k_threshold: 'K threshold',
  epochs: 'Epochs',
  batch_size: 'Batch size',
  window_size: 'Window size',
};

const renderMetricCard = (key, value) => {
  const label = metricLabels[key] || key.replace(/_/g, ' ');
  const formatted = typeof value === 'number' ? (Number.isInteger(value) ? value : value.toFixed(3)) : value;

  return `
    <div class="metric-card">
      <div class="metric-label">${label}</div>
      <div class="metric-value">${formatted}</div>
    </div>
  `;
};

const renderMetricGrid = (containerId, summary = {}) => {
  const container = document.getElementById(containerId);
  const entries = Object.entries(summary).filter(([key]) => key !== 'confusion_matrix');
  container.innerHTML = entries.length
    ? entries.map(([key, value]) => renderMetricCard(key, value)).join('')
    : '<div class="metric-card"><div class="metric-label">No data</div><div class="metric-value">-</div></div>';
};

const renderMatrix = (matrix) => {
  if (!matrix || !Array.isArray(matrix) || matrix.length !== 2) {
    return '<p>No matrix available yet.</p>';
  }

  const labels = [['TN', 'FP'], ['FN', 'TP']];
  return `
    <div class="matrix">
      ${matrix
        .map((row, rowIndex) =>
          row.map((value, colIndex) => `
            <div class="matrix-cell">
              <strong>${labels[rowIndex][colIndex]}:</strong>
              ${value}
            </div>
          `).join('')
        )
        .join('')}
    </div>
  `;
};

const renderSteps = (steps = []) => {
  if (!steps.length) {
    return '<p>No execution steps reported yet.</p>';
  }

  return steps
    .map(
      (step) => `
        <div class="step-item">
          <span class="step-tag ${step.status === 'success' ? 'success' : 'warning'}">${step.status}</span>
          <strong>${(step.step || 'step').replace(/_/g, ' ')}</strong>
          <div class="step-detail">${step.detail || ''}</div>
        </div>
      `
    )
    .join('');
};

const renderOverview = (training, evaluation) => {
  const pipelineName = document.getElementById('pipelineName');
  const statusPill = document.getElementById('statusPill');
  const modelName = document.getElementById('modelName');
  const datasetRows = document.getElementById('datasetRows');
  const windowCount = document.getElementById('windowCount');
  const thresholdValue = document.getElementById('thresholdValue');

  const report = evaluation || training;
  const summary = evaluation?.summary || {};
  const trainSummary = training?.summary || {};

  pipelineName.textContent = report?.pipeline || 'LSTM Autoencoder';
  statusPill.textContent = report?.status || 'Success';
  statusPill.className = `status-pill ${report?.status === 'success' ? 'success' : 'warning'}`;

  modelName.textContent = training?.model_name || evaluation?.model_file || 'lstm_autoencoder.keras';
  datasetRows.textContent = evaluation?.dataset?.rows ? evaluation.dataset.rows : (training?.dataset?.rows_loaded || '-');
  windowCount.textContent = evaluation?.dataset?.windows ? evaluation.dataset.windows : (training?.dataset?.windows_created || '-');
  thresholdValue.textContent = summary?.threshold ? Number(summary.threshold).toFixed(4) : (trainSummary?.threshold ? Number(trainSummary.threshold).toFixed(4) : '-');
};

const renderPerformanceChart = (training, evaluation) => {
  const container = document.getElementById('performanceChart');
  const trainSummary = training?.summary || {};
  const evalSummary = evaluation?.summary || {};

  const data = [
    { label: 'Train loss', value: Math.min(trainSummary.train_loss || 0, 0.12) / 0.12, color: '#5eead4' },
    { label: 'Val loss', value: Math.min(trainSummary.val_loss || 0, 0.12) / 0.12, color: '#93c5fd' },
    { label: 'Precision', value: evalSummary.precision || 0, color: '#34d399' },
    { label: 'Recall', value: evalSummary.recall || 0, color: '#fbbf24' },
    { label: 'F1', value: evalSummary.f1_score || 0, color: '#f87171' },
  ];

  const width = 620;
  const height = 190;
  const barWidth = 80;
  const gap = 28;
  const maxValue = 1;

  const bars = data.map((item, index) => {
    const x = 24 + index * (barWidth + gap);
    const barHeight = (item.value / maxValue) * 120;
    const y = height - 28 - barHeight;
    const valueText = item.label.includes('loss') ? Number(item.value * 0.12).toFixed(3) : Number(item.value).toFixed(3);

    return `
      <g>
        <rect x="${x}" y="${y}" width="${barWidth}" height="${barHeight}" rx="10" fill="${item.color}" opacity="0.9"></rect>
        <text x="${x + barWidth / 2}" y="${height - 10}" text-anchor="middle" fill="#adc3dc" font-size="11">${item.label}</text>
        <text x="${x + barWidth / 2}" y="${y - 8}" text-anchor="middle" fill="#edf6ff" font-size="10">${valueText}</text>
      </g>
    `;
  }).join('');

  container.innerHTML = `
    <svg class="chart-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="Model performance chart">
      <line x1="20" y1="150" x2="600" y2="150" stroke="rgba(148,163,184,0.4)" />
      ${bars}
    </svg>
  `;
};

const renderReport = (training, evaluation) => {
  renderOverview(training, evaluation);
  renderMetricGrid('trainingMetricsGrid', training?.summary || {});
  renderMetricGrid('evaluationMetricsGrid', evaluation?.summary || {});
  renderPerformanceChart(training, evaluation);

  const stepsList = document.getElementById('stepsList');
  const matrixBox = document.getElementById('matrixBox');
  const combinedSteps = [...(evaluation?.steps || []), ...(training?.steps || [])];

  stepsList.innerHTML = renderSteps(combinedSteps);
  matrixBox.innerHTML = renderMatrix(evaluation?.summary?.confusion_matrix || []);
};

const renderShapReport = (report) => {
  const featureList = document.getElementById('shapFeatureList');
  const anomalyList = document.getElementById('shapAnomalyList');

  if (!report) {
    featureList.innerHTML = '<p>Run the SHAP module to generate feature impact.</p>';
    anomalyList.innerHTML = '<p>No SHAP explanations available yet.</p>';
    return;
  }

  const features = report.global_feature_importance || [];
  featureList.innerHTML = features.length
    ? features.map((item) => `
        <div class="shap-feature-row">
          <div class="shap-feature-label"><strong>${item.feature}</strong><span>${item.percentage.toFixed(1)}%</span></div>
          <div class="shap-bar"><span style="width:${Math.max(item.percentage, 2)}%"></span></div>
        </div>
      `).join('')
    : '<p>No feature impact was found.</p>';

  const anomalies = report.explanations || [];
  anomalyList.innerHTML = anomalies.length
    ? anomalies.slice(0, 6).map((item) => `
        <article class="shap-anomaly-card">
          <div class="shap-anomaly-header">
            <strong>Window ${item.window_index}</strong>
            <span class="severity ${item.severity}">${item.severity}</span>
          </div>
          <p>${item.summary}</p>
          <div class="shap-meta">
            <span>Error ${item.reconstruction_error.toFixed(6)}</span>
            ${item.attack_type && item.attack_type !== 'normal' ? `<span>${item.attack_type}</span>` : ''}
          </div>
        </article>
      `).join('')
    : '<p>No anomalous windows were found.</p>';
};

const loadJSON = async (url) => {
  const response = await fetch(url, { cache: 'no-store' });
  if (!response.ok) {
    throw new Error(`Could not load ${url}`);
  }
  return response.json();
};

const loadReports = async () => {
  try {
    const [training, evaluation, shap] = await Promise.all([
      loadJSON(trainingReportUrl).catch(() => null),
      loadJSON(evaluationReportUrl).catch(() => null),
      loadJSON(shapReportUrl).catch(() => null),
    ]);
    renderReport(training, evaluation);
    renderShapReport(shap);
  } catch (error) {
    renderReport(null, null);
    renderShapReport(null);
  }
};

document.getElementById('refreshBtn').addEventListener('click', loadReports);
loadReports();
