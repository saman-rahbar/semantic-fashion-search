// Demo front end for the search API. No build step, no dependencies.

const EXAMPLES = [
  "I need an outfit to go to the beach this summer",
  "Rain jacket for a 6-year-old under $40",
  "What should I wear to a fall wedding as a guest?",
  "something to wear to a job interview",
  "warm gloves for my son under $20",
];
const LIMIT = 12;

const $ = (selector) => document.querySelector(selector);
const form = $("#search");
const input = $("#q");
const compare = $("#compare");
const results = $("#results");
const understood = $("#understood");
const template = $("#card");

for (const text of EXAMPLES) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = text;
  button.addEventListener("click", () => {
    input.value = text;
    run();
  });
  $("#examples").append(button);
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  run();
});
compare.addEventListener("change", () => input.value.trim() && run());

$("#theme").addEventListener("click", () => {
  const root = document.documentElement;
  const dark = root.dataset.theme
    ? root.dataset.theme === "dark"
    : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
});

async function search(query, engine) {
  const params = new URLSearchParams({ q: query, limit: String(LIMIT), engine });
  const response = await fetch(`api/search?${params}`);
  if (!response.ok) throw new Error(`Search failed (${response.status})`);
  return response.json();
}

async function run() {
  const query = input.value.trim();
  if (!query) return;
  const params = new URLSearchParams({ q: query });
  if (compare.checked) params.set("compare", "1");
  history.replaceState(null, "", `?${params}`);

  results.replaceChildren(message("loading", "Searching…"));
  try {
    if (compare.checked) {
      const [keyword, hybrid] = await Promise.all([search(query, "keyword"), search(query, "hybrid")]);
      showUnderstood(hybrid);
      results.replaceChildren(columns(keyword, hybrid));
    } else {
      const hybrid = await search(query, "hybrid");
      showUnderstood(hybrid);
      results.replaceChildren(grid(hybrid));
    }
  } catch (error) {
    understood.hidden = true;
    results.replaceChildren(message("error-state", `${error.message}. Is the server running?`));
  }
}

function showUnderstood(data) {
  const parts = [];
  const label = document.createElement("span");
  label.textContent = "Understood:";
  parts.push(label);
  if (data.interpreted.notes.length) {
    for (const note of data.interpreted.notes) parts.push(pill("constraint", note));
  } else {
    parts.push(pill("none", "no budget or audience"));
  }
  const looking = document.createElement("span");
  looking.textContent = "looking for";
  parts.push(looking, pill("text", data.interpreted.search_text));
  const timing = document.createElement("span");
  timing.className = "timing";
  timing.textContent = `${data.took_ms.toFixed(1)} ms`;
  parts.push(timing);
  understood.replaceChildren(...parts);
  understood.hidden = false;
}

function columns(keyword, hybrid) {
  const wrap = document.createElement("div");
  wrap.className = "columns";
  wrap.append(
    column("Keyword search", "Matches the words you typed, as most shops do today.", keyword, hybrid.interpreted),
    column("Semantic search", "Understands budget, audience and meaning.", hybrid, hybrid.interpreted),
  );
  return wrap;
}

function column(title, hint, data, interpreted) {
  const section = document.createElement("section");
  section.className = "column";
  const h = document.createElement("h2");
  h.textContent = title;
  const p = document.createElement("p");
  p.className = "hint";
  p.textContent = hint;
  section.append(h, p, grid(data, interpreted));
  return section;
}

function grid(data, interpreted = data.interpreted) {
  if (!data.results.length) {
    return message("empty-state", "Nothing in the catalog meets those constraints. Try a higher budget or a broader description.");
  }
  const container = document.createElement("div");
  container.className = "grid";
  data.results.forEach((item, index) => container.append(card(item, index, interpreted)));
  return container;
}

function card(item, index, interpreted) {
  const node = template.content.firstElementChild.cloneNode(true);
  node.style.animationDelay = `${Math.min(index, 11) * 25}ms`;
  const media = node.querySelector(".media");
  media.href = item.url;
  const img = node.querySelector("img");
  if (item.image_url) {
    img.src = item.image_url;
    img.alt = item.title;
    img.addEventListener("error", () => media.classList.add("empty"));
  } else {
    media.classList.add("empty");
    img.remove();
  }
  const title = node.querySelector(".title");
  title.href = item.url;
  title.textContent = item.title;
  title.title = item.title;
  node.querySelector(".price").textContent = item.price != null ? `$${item.price.toFixed(2)}` : "Price not listed";
  const rating = node.querySelector(".rating");
  if (item.rating != null) {
    const stars = document.createElement("b");
    stars.textContent = `★ ${item.rating.toFixed(1)}`;
    rating.append(stars, ` (${item.rating_count.toLocaleString()})`);
  }

  const tags = node.querySelector(".tags");
  if (item.audience !== "unknown") tags.append(tag(item.audience));
  if (interpreted.max_price != null && (item.price == null || item.price > interpreted.max_price)) {
    tags.append(tag(`over $${interpreted.max_price}`, "miss"));
  }
  if (interpreted.audiences && !interpreted.audiences.includes(item.audience)) {
    tags.append(tag(`not for ${interpreted.notes.find((n) => n.startsWith("for "))?.slice(4) ?? "this shopper"}`, "miss"));
  }

  node.querySelector(".why").append(...explain(item.why));
  return node;
}

function explain(why) {
  const parts = [];
  const strong = document.createElement("strong");
  strong.textContent = "Why: ";
  parts.push(strong);
  const reasons = [];
  if (why.matched_terms.length) reasons.push(`mentions ${why.matched_terms.join(", ")}`);
  if (why.semantic_rank) reasons.push(`meaning match #${why.semantic_rank}`);
  if (why.keyword_rank) reasons.push(`keyword match #${why.keyword_rank}`);
  parts.push(reasons.join(" · ") || "closest available match");
  return parts;
}

function pill(kind, text) {
  const span = document.createElement("span");
  span.className = `pill ${kind}`;
  span.textContent = text;
  return span;
}

function tag(text, kind = "") {
  const span = document.createElement("span");
  span.className = `tag ${kind}`.trim();
  span.textContent = text;
  return span;
}

function message(kind, text) {
  const div = document.createElement("div");
  div.className = kind;
  div.textContent = text;
  return div;
}

fetch("api/health")
  .then((response) => response.json())
  .then((health) => {
    if (health.products) $("#count").textContent = health.products.toLocaleString();
  })
  .catch(() => {});

const initial = new URLSearchParams(location.search);
if (initial.get("compare") === "1") compare.checked = true;
if (initial.get("q")) {
  input.value = initial.get("q");
  run();
} else {
  input.focus();
}
