(function () {
  const form = document.getElementById('form');
  const errBox = document.getElementById('error');
  const btn = document.getElementById('submit');
  const $ = (id) => document.getElementById(id);
  const colors = { Low: '#1b998b', Medium: '#e0a526', High: '#d1495b' };

  function showError(msg) { errBox.textContent = msg; errBox.hidden = !msg; }

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    showError('');
    if (!form.checkValidity()) { form.reportValidity(); return; }

    const fd = new FormData(form);
    const data = Object.fromEntries(fd.entries());
    data.own_car = form.own_car.checked ? 'Y' : 'N';
    data.own_realty = form.own_realty.checked ? 'Y' : 'N';

    btn.disabled = true; btn.textContent = 'Analysing…';
    try {
      const res = await fetch('/api/predict', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(data)
      });
      const out = await res.json();
      if (!res.ok) throw new Error(out.error || 'Request failed');
      render(out);
    } catch (err) {
      showError(err.message);
    } finally {
      btn.disabled = false; btn.textContent = 'Assess default risk';
    }
  });

  form.addEventListener('reset', () => {
    showError('');
    $('output').hidden = true; $('placeholder').hidden = false;
  });

  function render(r) {
    $('placeholder').hidden = true; $('output').hidden = false;
    const p = r.probability_default, c = colors[r.risk_level];
    $('prob').textContent = (p * 100).toFixed(1) + '%';
    const arc = $('arc');
    arc.style.stroke = c;
    arc.style.strokeDashoffset = 251 * (1 - Math.min(p, 1));
    const badge = $('badge');
    badge.textContent = r.risk_level + ' risk';
    badge.className = 'pill pill-' + r.risk_level.toLowerCase();
    $('reco').textContent = r.recommendation;
    $('score').textContent = r.score + ' / 100';
    $('m1').textContent = r.metrics.credit_to_income.toFixed(2) + '×';
    $('m2').textContent = (r.metrics.annuity_to_income * 100).toFixed(1) + '%';
    $('m3').textContent = (r.metrics.loan_to_value * 100).toFixed(0) + '%';
    $('m4').textContent = r.metrics.implied_term_years.toFixed(1) + ' yrs';
    if (window.matchMedia('(max-width: 900px)').matches) {
      $('result').scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }
})();
