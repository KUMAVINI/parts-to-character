// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 KUMAVINI
// The page is written in Korean; en.json holds [Korean, English] pairs ({0}, {1} = anything, translated again).
// ?lang=en or ?lang=ko chooses, then the button, then the browser's language.
(() => {
  const asked = new URLSearchParams(location.search).get('lang');
  if (asked) localStorage.setItem('studio-lang', asked);
  const lang = (asked || localStorage.getItem('studio-lang') || (navigator.language || '').startsWith('ko') && 'ko' || 'en') === 'ko' ? 'ko' : 'en';
  document.documentElement.lang = lang;
  addEventListener('DOMContentLoaded', () => {
    const b = document.getElementById('lang');
    b.textContent = lang === 'ko' ? 'English' : '한국어';
    b.onclick = () => { localStorage.setItem('studio-lang', lang === 'ko' ? 'en' : 'ko'); location.href = location.pathname; };
  });
  if (lang === 'ko') return;

  const ko = /[가-힣]/, exact = new Map(), shapes = [];
  const say = s => {
    if (!s || !ko.test(s)) return s;
    const t = s.trim().replace(/\s+/g, ' ');
    if (exact.has(t)) return s.replace(s.trim(), () => exact.get(t));
    for (const [re, en] of shapes) {
      const m = re.exec(t);
      if (m) return en.replace(/\{(\d)\}/g, (_, i) => say(m[+i + 1]));
    }
    return t.includes(' · ') ? t.split(' · ').map(say).join(' · ') : s;
  };
  const node = n => {
    if (n.nodeType === 3) { const t = say(n.data); if (t !== n.data) n.data = t; return; }
    if (n.nodeType !== 1 || n.tagName === 'SCRIPT' || n.tagName === 'STYLE' || n.id === 'lang') return;
    for (const a of ['title', 'placeholder', 'aria-label']) if (n.hasAttribute(a)) { const v = n.getAttribute(a), t = say(v); if (t !== v) n.setAttribute(a, t); }
    n.childNodes.forEach(node);
  };
  fetch('en.json').then(r => r.json()).then(pairs => {
    for (const [a, b] of pairs) {
      if (!a.includes('{0}')) exact.set(a, b);
      else shapes.push([new RegExp('^' + a.replace(/[.*+?^$()|[\]\\]/g, '\\$&').replace(/\{\d\}/g, '(.*?)') + '$', 's'), b]);
    }
    const start = () => {
      node(document.body);
      new MutationObserver(l => l.forEach(m => m.type === 'characterData' ? node(m.target) : m.addedNodes.forEach(node)))
        .observe(document.body, { childList: true, subtree: true, characterData: true });
    };
    document.readyState === 'loading' ? addEventListener('DOMContentLoaded', start) : start();
  });
})();
