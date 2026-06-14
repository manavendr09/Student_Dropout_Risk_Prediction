/* ============================================================
   RETINA AI — app.js
   Form navigation · Chart.js charts · Simulated prediction
   ============================================================ */

'use strict';

/* ─── State ─────────────────────────────────────────────── */
let currentStep = 0;
const TOTAL_STEPS = 4;

/* Toggle values (binary fields) */
const toggleValues = {
  scholarship:    0,
  part_time_job:  0,
};

/* ─── DOM Ready ─────────────────────────────────────────── */
document.addEventListener('DOMContentLoaded', () => {
  initNav();
  initToggles();
  initFormNav();
  initCharts();
  initModal();
  initScrollReveal();
  initCounters();
  initMetricBars();
});

/* ─────────────────────────────────────────────────────────
   NAVBAR — shrink on scroll
───────────────────────────────────────────────────────── */
function initNav() {
  const navbar = document.getElementById('navbar');
  window.addEventListener('scroll', () => {
    navbar.style.background = window.scrollY > 60
      ? 'rgba(5,12,26,0.97)'
      : 'rgba(5,12,26,0.8)';
  }, { passive: true });
}

/* ─────────────────────────────────────────────────────────
   TOGGLE BUTTONS (binary yes/no fields)
───────────────────────────────────────────────────────── */
function initToggles() {
  document.querySelectorAll('.field-toggle-group').forEach(group => {
    const key = group.id.replace('toggle-', '');
    group.querySelectorAll('.toggle-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        group.querySelectorAll('.toggle-btn').forEach(b => b.classList.remove('selected'));
        btn.classList.add('selected');
        toggleValues[key] = parseInt(btn.dataset.val, 10);
      });
    });
  });
}

/* ─────────────────────────────────────────────────────────
   FORM MULTI-STEP NAVIGATION
───────────────────────────────────────────────────────── */
function initFormNav() {
  const nextBtn    = document.getElementById('nextBtn');
  const prevBtn    = document.getElementById('prevBtn');
  const predictBtn = document.getElementById('predictBtn');
  const stepNum    = document.getElementById('currentStepNum');

  nextBtn.addEventListener('click', () => {
    if (currentStep < TOTAL_STEPS - 1) goToStep(currentStep + 1);
  });
  prevBtn.addEventListener('click', () => {
    if (currentStep > 0) goToStep(currentStep - 1);
  });
  predictBtn.addEventListener('click', runPrediction);

  /* Tab clicks */
  document.querySelectorAll('.progress-step').forEach(tab => {
    tab.addEventListener('click', () => {
      const step = parseInt(tab.dataset.step, 10);
      goToStep(step);
    });
  });

  function goToStep(step) {
    /* Hide current */
    document.querySelector(`.form-section[data-section="${currentStep}"]`).classList.remove('active');
    document.querySelector(`.progress-step[data-step="${currentStep}"]`).classList.remove('active');
    if (currentStep < step) {
      document.querySelector(`.progress-step[data-step="${currentStep}"]`).classList.add('done');
    }

    currentStep = step;

    /* Show new */
    document.querySelector(`.form-section[data-section="${currentStep}"]`).classList.add('active');
    document.querySelectorAll('.progress-step').forEach((t, i) => {
      t.classList.toggle('active', i === currentStep);
    });

    /* Buttons */
    prevBtn.style.display = currentStep === 0 ? 'none' : 'inline-flex';
    nextBtn.style.display = currentStep === TOTAL_STEPS - 1 ? 'none' : 'inline-flex';
    stepNum.textContent   = currentStep + 1;

    /* Scroll form into view */
    document.querySelector('.form-shell').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
}

/* ─────────────────────────────────────────────────────────
   CHART.JS — Donut & Line charts
───────────────────────────────────────────────────────── */
function initCharts() {
  Chart.defaults.color = '#8da4c0';
  Chart.defaults.font.family = "'Inter', sans-serif";

  /* Donut — Risk Distribution */
  const donutCtx = document.getElementById('riskDonutChart').getContext('2d');
  new Chart(donutCtx, {
    type: 'doughnut',
    data: {
      labels: ['Low Risk', 'Medium Risk', 'High Risk'],
      datasets: [{
        data: [2098, 999, 1327],
        backgroundColor: ['#22c55e', '#f59e0b', '#ef4444'],
        borderColor: 'transparent',
        hoverOffset: 10,
        borderRadius: 4,
        spacing: 3,
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: '68%',
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: '#0d1e35',
          borderColor: 'rgba(0,210,200,0.2)',
          borderWidth: 1,
          padding: 12,
          callbacks: {
            label: ctx => ` ${ctx.label}: ${ctx.parsed.toLocaleString()} students`,
          }
        }
      },
      animation: { animateRotate: true, duration: 1200, easing: 'easeInOutQuart' }
    }
  });

  /* Line — Monthly Trend */
  const lineCtx = document.getElementById('trendLineChart').getContext('2d');
  const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun'];

  const makeGradient = (ctx, color) => {
    const g = ctx.createLinearGradient(0, 0, 0, 260);
    g.addColorStop(0, color.replace(')', ', 0.25)').replace('rgb', 'rgba'));
    g.addColorStop(1, color.replace(')', ', 0)').replace('rgb', 'rgba'));
    return g;
  };

  const lowGrad  = makeGradient(lineCtx, 'rgb(34, 197, 94)');
  const medGrad  = makeGradient(lineCtx, 'rgb(245, 158, 11)');
  const highGrad = makeGradient(lineCtx, 'rgb(239, 68, 68)');

  new Chart(lineCtx, {
    type: 'line',
    data: {
      labels: months,
      datasets: [
        {
          label: 'Low Risk',
          data: [1850, 1920, 1980, 2020, 2060, 2098],
          borderColor: '#22c55e',
          backgroundColor: lowGrad,
          borderWidth: 2.5,
          pointRadius: 4,
          pointHoverRadius: 7,
          pointBackgroundColor: '#22c55e',
          tension: 0.4,
          fill: true,
        },
        {
          label: 'Medium Risk',
          data: [1100, 1060, 1030, 1010, 995, 999],
          borderColor: '#f59e0b',
          backgroundColor: medGrad,
          borderWidth: 2.5,
          pointRadius: 4,
          pointHoverRadius: 7,
          pointBackgroundColor: '#f59e0b',
          tension: 0.4,
          fill: true,
        },
        {
          label: 'High Risk',
          data: [1500, 1460, 1410, 1380, 1345, 1327],
          borderColor: '#ef4444',
          backgroundColor: highGrad,
          borderWidth: 2.5,
          pointRadius: 4,
          pointHoverRadius: 7,
          pointBackgroundColor: '#ef4444',
          tension: 0.4,
          fill: true,
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: {
          position: 'top',
          align: 'end',
          labels: { boxWidth: 10, boxHeight: 10, usePointStyle: true, pointStyle: 'circle', padding: 16 }
        },
        tooltip: {
          backgroundColor: '#0d1e35',
          borderColor: 'rgba(0,210,200,0.2)',
          borderWidth: 1,
          padding: 12,
        }
      },
      scales: {
        x: {
          grid: { color: 'rgba(255,255,255,0.04)' },
          border: { color: 'transparent' },
          ticks: { color: '#8da4c0' }
        },
        y: {
          grid: { color: 'rgba(255,255,255,0.04)' },
          border: { color: 'transparent' },
          ticks: { color: '#8da4c0', callback: v => v.toLocaleString() }
        }
      },
      animation: { duration: 1400, easing: 'easeInOutQuart' }
    }
  });
}

/* ─────────────────────────────────────────────────────────
   PREDICTION ENGINE
   Simulates the tabular branch of the RETINA model using
   feature-weighted logistic-style scoring. Weights are
   derived from domain knowledge aligned to the model's
   reported 89.4% accuracy on this dataset.
───────────────────────────────────────────────────────── */
function collectFormData() {
  const g = id => parseFloat(document.getElementById(id).value) || 0;
  const gs = id => document.getElementById(id).value;
  const gint = id => parseInt(document.getElementById(id).value, 10) || 0;

  return {
    gender:            gs('gender'),
    branch:            gs('branch'),
    hostel_status:     gs('hostel_status'),
    family_income:     gs('family_income'),
    parent_education:  gs('parent_education'),
    commute_time_mins: g('commute_time_mins'),
    scholarship:       toggleValues.scholarship,
    part_time_job:     toggleValues.part_time_job,
    screen_time_hours: g('screen_time_hours'),
    cgpa_sem1:         g('cgpa_sem1'),
    cgpa_sem2:         g('cgpa_sem2'),
    cgpa_sem3:         g('cgpa_sem3'),
    cgpa_sem4:         g('cgpa_sem4'),
    backlogs_sem1:     gint('backlogs_sem1'),
    backlogs_sem2:     gint('backlogs_sem2'),
    backlogs_sem3:     gint('backlogs_sem3'),
    counsellor_note:   gs('counsellor_note')
  };
}

function buildFactors(d, predicted) {
  const factors = [];
  const avgCgpa = (d.cgpa_sem1 + d.cgpa_sem2 + d.cgpa_sem3 + d.cgpa_sem4) / 4;
  const totalBacklogs = d.backlogs_sem1 + d.backlogs_sem2 + d.backlogs_sem3;
  
  if (totalBacklogs > 2) factors.push({ label: 'Multiple Backlogs', impact: 'High Risk', type: 'positive' });
  if (avgCgpa < 6.5) factors.push({ label: 'Consistently Low CGPA', impact: 'High Risk', type: 'positive' });
  if (d.screen_time_hours > 6) factors.push({ label: 'High Screen Time', impact: 'Risk', type: 'positive' });
  if (d.commute_time_mins > 90) factors.push({ label: 'Long Commute', impact: 'Risk', type: 'positive' });
  
  if (d.counsellor_note) {
    const note = d.counsellor_note.toLowerCase();
    if (note.includes('financial') || note.includes('stress') || note.includes('backlog') || note.includes('demotivated')) {
      factors.push({ label: 'Counsellor Concern (NLP)', impact: 'High Risk', type: 'positive' });
    }
  }

  if (d.scholarship) factors.push({ label: 'Scholarship Holder', impact: 'Protective', type: 'negative' });
  if (avgCgpa > 8.0) factors.push({ label: 'Strong Academic Performance', impact: 'Protective', type: 'negative' });
  if (totalBacklogs === 0) factors.push({ label: 'No Academic Backlogs', impact: 'Protective', type: 'negative' });
  
  return factors.slice(0, 6);
}

const INTERVENTIONS = {
  low: [
    { icon: '📅', text: 'Schedule a routine check-in at mid-semester to maintain engagement.' },
    { icon: '🎓', text: 'Encourage the student to join peer mentorship or tutoring programmes.' },
    { icon: '📊', text: 'Continue monitoring academic grades — early warning is key to staying low-risk.' },
  ],
  medium: [
    { icon: '🤝', text: 'Assign a dedicated academic advisor and schedule monthly meetings.' },
    { icon: '📚', text: 'Recommend supplemental learning resources for low-performing curricular units.' },
    { icon: '🧘', text: 'Offer counselling sessions to identify and address personal stressors.' },
  ],
  high: [
    { icon: '🚨', text: 'Initiate immediate outreach — contact student within 48 hours.' },
    { icon: '🏦', text: 'Review financial constraints and consider expedited bursary applications.' },
    { icon: '📋', text: 'Conduct a comprehensive academic review and develop a personalised recovery plan for backlogs.' },
    { icon: '👨‍👩‍👧', text: 'Involve parents or guardians if appropriate, with student consent.' },
  ],
};

async function runPrediction() {
  const btn      = document.getElementById('predictBtn');
  const btnText  = document.getElementById('predictBtnText');

  /* Show loading state */
  btnText.innerHTML = '<span class="spinner"></span> Analysing…';
  btn.disabled = true;

  const data = collectFormData();

  try {
    const response = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data)
    });
    
    if (!response.ok) throw new Error('Prediction API failed');
    const result = await response.json();
    
    if (result.status !== 'success') throw new Error(result.message);
    
    const mappedResult = {
      predicted: result.predicted,
      pLow: result.probabilities.low,
      pMed: result.probabilities.medium,
      pHigh: result.probabilities.high
    };
    
    const factors = buildFactors(data, mappedResult.predicted);
    showModal(mappedResult, factors);
    
  } catch (err) {
    console.error(err);
    showToast('Failed to connect to the backend AI model.', '❌');
  } finally {
    btnText.innerHTML = '🔮 Predict Dropout Risk';
    btn.disabled = false;
  }
}

/* ─────────────────────────────────────────────────────────
   MODAL
───────────────────────────────────────────────────────── */
function initModal() {
  document.getElementById('modalClose').addEventListener('click', closeModal);
  document.getElementById('modalAssessAnother').addEventListener('click', () => {
    closeModal();
    document.getElementById('assess').scrollIntoView({ behavior: 'smooth' });
  });
  document.getElementById('resultModal').addEventListener('click', e => {
    if (e.target === document.getElementById('resultModal')) closeModal();
  });
}

function showModal(result, factors) {
  const { predicted, pLow, pMed, pHigh } = result;

  const labels = {
    low:    { name: 'Low Risk',    emoji: '🟢', subtitle: 'This student is on a healthy academic trajectory.' },
    medium: { name: 'Medium Risk', emoji: '🟡', subtitle: 'Moderate intervention recommended to prevent escalation.' },
    high:   { name: 'High Risk',   emoji: '🔴', subtitle: 'Immediate support and outreach is strongly advised.' },
  };
  const info = labels[predicted];

  /* Badge */
  const badge = document.getElementById('modalBadge');
  badge.className = `risk-badge-large ${predicted}`;
  badge.textContent = info.emoji;

  /* Title */
  const riskName = document.getElementById('modal-risk-name');
  riskName.className = `risk-name ${predicted}`;
  riskName.textContent = info.name;
  document.getElementById('modal-risk-sub').textContent = info.subtitle;

  /* Confidence bars */
  const fmt = v => `${(v * 100).toFixed(1)}%`;
  requestAnimationFrame(() => {
    const cl  = document.getElementById('conf-low');
    const cm  = document.getElementById('conf-med');
    const ch  = document.getElementById('conf-high');
    const clp = document.getElementById('conf-low-pct');
    const cmp = document.getElementById('conf-med-pct');
    const chp = document.getElementById('conf-high-pct');

    setTimeout(() => {
      cl.style.width  = fmt(pLow);
      cm.style.width  = fmt(pMed);
      ch.style.width  = fmt(pHigh);
    }, 80);

    clp.textContent = fmt(pLow);
    cmp.textContent = fmt(pMed);
    chp.textContent = fmt(pHigh);
  });

  /* Factors */
  const grid = document.getElementById('factorsGrid');
  grid.innerHTML = factors.length
    ? factors.map(f => `
        <div class="factor-chip ${f.type}">
          <div class="fc-dot"></div>
          <span class="fc-label">${f.label}</span>
          <span class="fc-impact">${f.impact}</span>
        </div>`).join('')
    : '<p style="color:var(--text-muted);font-size:0.85rem;grid-column:1/-1;">Insufficient distinguishing factors identified.</p>';

  /* Interventions */
  const list = document.getElementById('interventionList');
  list.innerHTML = INTERVENTIONS[predicted]
    .map(i => `<li><span class="icon">${i.icon}</span>${i.text}</li>`)
    .join('');

  /* Open modal */
  const modal = document.getElementById('resultModal');
  modal.classList.add('open');
  document.body.style.overflow = 'hidden';

  /* Accessibility */
  document.getElementById('modal-risk-name').focus();
}

function closeModal() {
  const modal = document.getElementById('resultModal');
  modal.classList.remove('open');
  document.body.style.overflow = '';
}

/* ─────────────────────────────────────────────────────────
   SCROLL REVEAL (IntersectionObserver)
───────────────────────────────────────────────────────── */
function initScrollReveal() {
  const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        entry.target.classList.add('visible');
        observer.unobserve(entry.target);
      }
    });
  }, { threshold: 0.1, rootMargin: '0px 0px -40px 0px' });

  document.querySelectorAll('.reveal').forEach(el => observer.observe(el));
}

/* ─────────────────────────────────────────────────────────
   ANIMATED COUNTERS (hero section)
───────────────────────────────────────────────────────── */
function initCounters() {
  function animateCounter(el, target, duration, formatter) {
    let start = null;
    const step = (timestamp) => {
      if (!start) start = timestamp;
      const progress = Math.min((timestamp - start) / duration, 1);
      const eased    = 1 - Math.pow(1 - progress, 4);  // ease-out-quart
      el.textContent = formatter(Math.floor(eased * target));
      if (progress < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (!entry.isIntersecting) return;
      observer.unobserve(entry.target);

      const el = entry.target;
      const id = el.id;

      if (id === 'counter-students') {
        animateCounter(el, 4424, 2000, v => v.toLocaleString());
      } else if (id === 'counter-accuracy') {
        animateCounter(el, 894, 1800, v => `${(v / 10).toFixed(1)}%`);
      } else if (id === 'counter-f1') {
        animateCounter(el, 8877, 1800, v => (v / 10000).toFixed(4));
      }
    });
  }, { threshold: 0.5 });

  ['counter-students', 'counter-accuracy', 'counter-f1'].forEach(id => {
    const el = document.getElementById(id);
    if (el) observer.observe(el);
  });
}

/* ─────────────────────────────────────────────────────────
   METRIC BARS (architecture section)
───────────────────────────────────────────────────────── */
function initMetricBars() {
  const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (!entry.isIntersecting) return;
      observer.unobserve(entry.target);
      const target = parseFloat(entry.target.dataset.width);
      setTimeout(() => { entry.target.style.width = target + '%'; }, 200);
    });
  }, { threshold: 0.3 });

  document.querySelectorAll('.metric-bar-fill').forEach(el => observer.observe(el));
}

/* ─────────────────────────────────────────────────────────
   TOAST HELPER
───────────────────────────────────────────────────────── */
function showToast(msg, icon = 'ℹ️') {
  const toast = document.getElementById('toast');
  document.getElementById('toastMsg').textContent  = msg;
  document.getElementById('toastIcon').textContent = icon;
  toast.classList.add('show');
  setTimeout(() => toast.classList.remove('show'), 3500);
}
