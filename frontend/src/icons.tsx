/* Standard Unicode / HTML-entity symbols. U+FE0E asks for the plain text glyph (never a colour emoji). */
const T = '︎'

export const I = {
  play: '▶' + T,       // ▶ &#9654;
  info: 'ⓘ',       // ℹ &#8505;
  plus: '+',
  check: '✓',          // ✓ &#10003;
  up: '▲' + T,         // ▲ &#9650;
  down: '▼' + T,       // ▼ &#9660;
  love: '♥' + T,       // ♥ &hearts;
  close: '✕',          // ✕ &#10005;
  search: '⌕',         // ⌕ &#8981;
  home: '⌂',           // ⌂ &#8962;
  films: '▣',          // ▣ &#9635;
  series: '≡',         // ≡ &equiv;
  list: '☆' + T,       // ☆ &#9734;
  lab: '∑',            // ∑ &sum;
  prev: '←',           // ← &larr;
  next: '→',           // → &rarr;
  sound: '♪' + T,      // ♪ &#9834;
  star: '★' + T,       // ★ &#9733;
  dot: '●' + T,        // ● &#9679;
  swap: '⇄',           // ⇄ &#8644;
}

export const Icon = ({ s }: { s: string }) => <span className="ic" aria-hidden="true">{s}</span>
