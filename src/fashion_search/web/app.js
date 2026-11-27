// Demo page for the search API. Plain JavaScript, no build step.

const EXAMPLES = [
  "I need an outfit to go to the beach this summer",
  "Rain jacket for a 6-year-old under $40",
  "What should I wear to a fall wedding as a guest?",
  "something to wear to a job interview",
  "warm gloves for my son under $20",
];
const LIMIT = 12;
const ICON_CHECK = '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="m2.5 6.3 2.2 2.2 4.8-5"/></svg>';

const $ = (selector) => document.querySelector(selector);
const input = $("#q");
const results = $("#results");
const toolbar = $("#toolbar");
const understood = $("#understood");
const template = $("#card");
let mode = "single";

// --- Wiring -------------------------------------------------------------------------------

for (const text of EXAMPLES) {
  const button = element("button", { type: "button" }, text);
  button.addEventListener("click", () => {
    input.value = text;
    run();
  });
  $("#examples").append(button);
}

$("#search").addEventListener("submit", (event) => {
  event.preventDefault();
  run();
});

for (const button of document.querySelectorAll(".segmented button")) {
  button.addEventListener("click", () => setMode(button.dataset.mode, true));
}

$("#theme").addEventListener("click", () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
});

fetch("api/health")
  .then((response) => response.json())
  .then((health) => {
    if (health.products) $("#count").textContent = health.products.toLocaleString();
  })
  .catch(() => {});

const initial = new URLSearchParams(location.search);
setMode(initial.get("compare") === "1" ? "compare" : "single", false);
if (initial.get("q")) {
  input.value = initial.get("q");
  run();
} else {
  input.focus();
}

// --- Searching ----------------------------------------------------------------------------

function setMode(next, rerun) {
  mode = next;
  for (const button of document.querySelectorAll(".segmented button")) {
    button.setAttribute("aria-pressed", String(button.dataset.mode === mode));
  }
  if (rerun && input.value.trim()) run();
}

async function search(query, engine) {
  const params = new URLSearchParams({ q: query, limit: String(LIMIT), engine });
  const response = await fetch(`api/search?${params}`);
  if (!response.ok) throw new Error(`The search service answered ${response.status}`);
  return response.json();
}

async function run() {
  const query = input.value.trim();
  if (!query) return;
  const params = new URLSearchParams({ q: query });
  if (mode === "compare") params.set("compare", "1");
  history.replaceState(null, "", `?${params}`);

  toolbar.hidden = false;
  results.replaceChildren(mode === "compare" ? columns(skeleton(6), skeleton(6)) : skeleton(LIMIT));
  try {
    if (mode === "compare") {
      const [keyword, hybrid] = await Promise.all([search(query, "keyword"), search(query, "hybrid")]);
      showUnderstood(hybrid);
      results.replaceChildren(
        columns(
          column("What most shops do today", "Keyword search", keyword, hybrid.interpreted),
          column("Reads budget, audience and meaning", "This service", hybrid, hybrid.interpreted),
        ),
      );
    } else {
      const hybrid = await search(query, "hybrid");
      showUnderstood(hybrid);
      results.replaceChildren(grid(hybrid, hybrid.interpreted));
    }
  } catch (error) {
    understood.replaceChildren();
    results.replaceChildren(notice("Search is unavailable", `${error.message}. Is the server running?`));
  }
}

// --- Rendering ----------------------------------------------------------------------------

function showUnderstood(data) {
  const parts = [element("span", { class: "kicker" }, "We read")];
  if (data.interpreted.notes.length) {
    for (const note of data.interpreted.notes) {
      const pill = element("span", { class: "pill" });
      pill.innerHTML = ICON_CHECK;
      pill.append(capitalise(note));
      parts.push(pill);
    }
  } else {
    parts.push(element("span", { class: "pill quiet" }, "No budget or audience"));
  }
  parts.push(
    element("span", { class: "kicker" }, "Looking for"),
    element("span", { class: "looking" }, `“${data.interpreted.search_text}”`),
    element("span", { class: "timing" }, `${data.took_ms.toFixed(1)} ms`),
  );
  understood.replaceChildren(...parts);
}

function columns(left, right) {
  const wrap = element("div", { class: "columns" });
  wrap.append(left, right);
  return wrap;
}

function column(kicker, title, data, interpreted) {
  const section = element("section", { class: "column" });
  const head = element("header", { class: "column-head" });
  head.append(element("span", { class: "kicker" }, kicker), element("h2", {}, title));
  const verdict = verdictFor(data.results, interpreted);
  if (verdict) head.append(verdict);
  section.append(head, grid(data, interpreted));
  return section;
}

function verdictFor(items, interpreted) {
  if (!interpreted.notes.length || !items.length) return null;
  const misses = items.filter((item) => problems(item, interpreted).length).length;
  if (misses === 0) return element("p", { class: "verdict good" }, `All ${items.length} fit the budget and audience`);
  return element("p", { class: "verdict bad" }, `${misses} of ${items.length} break the budget or audience`);
}

function grid(data, interpreted) {
  if (!data.results.length) {
    return notice("Nothing fits those constraints", "Try a higher budget or a broader description.");
  }
  const container = element("div", { class: "grid" });
  data.results.forEach((item, index) => container.append(card(item, index, interpreted)));
  return container;
}

function card(item, index, interpreted) {
  const node = template.content.firstElementChild.cloneNode(true);
  node.style.animationDelay = `${Math.min(index, 11) * 30}ms`;

  const media = node.querySelector(".media");
  media.href = item.url;
  node.querySelector(".rank").textContent = String(index + 1).padStart(2, "0");
  const img = node.querySelector("img");
  if (item.image_url) {
    img.src = item.image_url;
    img.alt = item.title;
    img.addEventListener("error", () => media.classList.add("empty"));
  } else {
    img.remove();
    media.classList.add("empty");
  }

  const title = node.querySelector(".title");
  title.href = item.url;
  title.textContent = item.title;
  title.title = item.title;
  node.querySelector(".price").textContent = item.price != null ? `$${item.price.toFixed(2)}` : "Price not listed";
  if (item.rating != null) {
    const rating = node.querySelector(".rating");
    rating.append(element("b", {}, `★ ${item.rating.toFixed(1)}`), ` · ${item.rating_count.toLocaleString()}`);
  }

  const tags = node.querySelector(".tags");
  if (item.audience !== "unknown") tags.append(element("span", { class: "tag" }, item.audience));
  for (const problem of problems(item, interpreted)) tags.append(element("span", { class: "tag miss" }, problem));

  node.querySelector(".why").textContent = explain(item.why);
  return node;
}

function problems(item, interpreted) {
  const found = [];
  if (interpreted.max_price != null && (item.price == null || item.price > interpreted.max_price)) {
    found.push(`over $${interpreted.max_price}`);
  }
  if (interpreted.min_price != null && (item.price == null || item.price < interpreted.min_price)) {
    found.push(`under $${interpreted.min_price}`);
  }
  if (interpreted.audiences && !interpreted.audiences.includes(item.audience)) {
    const who = interpreted.notes.find((note) => note.startsWith("for "));
    found.push(who ? `not ${who}` : "wrong audience");
  }
  return found;
}

function explain(why) {
  const reasons = [];
  if (why.matched_terms.length) reasons.push(`Matched ${why.matched_terms.join(", ")}.`);
  const ranks = [];
  if (why.semantic_rank) ranks.push(`meaning #${why.semantic_rank}`);
  if (why.keyword_rank) ranks.push(`keyword #${why.keyword_rank}`);
  if (ranks.length) reasons.push(`${capitalise(ranks.join(", "))}.`);
  return reasons.join(" ") || "Closest match available.";
}

function skeleton(count) {
  const container = element("div", { class: "grid" });
  for (let i = 0; i < count; i += 1) {
    const placeholder = element("div", { class: "card skeleton" });
    placeholder.append(
      element("div", { class: "media" }),
      element("div", { class: "line" }),
      element("div", { class: "line short" }),
    );
    container.append(placeholder);
  }
  return container;
}

function notice(title, text) {
  const box = element("div", { class: "notice" });
  box.append(element("strong", {}, title), text);
  return box;
}

function element(tag, attributes = {}, text) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

function capitalise(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}
