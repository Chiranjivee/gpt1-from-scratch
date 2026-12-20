// MathJax settings for pymdownx.arithmatex (generic mode): the extension wraps
// maths in <span class="arithmatex">, and MathJax typesets only those spans.
window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex"
  }
};
