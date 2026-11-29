/*
  Small page helpers for the standalone game (the game itself is in training.js).
    data-confirm="text"  ask before submitting a form
    data-width="40"      set a bar's width to 40% (the security policy forbids inline styles)
*/
(function () {
  "use strict";
  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll("form[data-confirm]").forEach(function (form) {
      form.addEventListener("submit", function (event) {
        if (!window.confirm(form.getAttribute("data-confirm"))) { event.preventDefault(); }
      });
    });
    document.querySelectorAll("[data-width]").forEach(function (el) {
      var pct = Math.max(0, Math.min(100, parseFloat(el.getAttribute("data-width")) || 0));
      el.style.width = pct + "%";
    });
  });
})();
