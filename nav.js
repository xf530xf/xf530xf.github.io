/*
 * Site navigation (shared by every page).
 *
 * To change the menu, edit NAV below — every page picks it up automatically.
 *   label    : text shown in the menu
 *   href     : page to open. Leave it out on a leaf item and the item links to
 *              coming-soon.html (shown as "Under construction" with a "Soon" tag).
 *   children : sub-items, unfolded underneath when the item is clicked
 *   locked   : true → shows a 🔒 "Limited access" mark
 */
const NAV = [
  { label: "Home", href: "index.html" },
  {
    label: "Biomedical Laboratory Science (BLS)",
    children: [
      { label: "General Information", href: "index.html" }, // for now: same content as Home
      {
        label: "Student/Employer Exchange",
        children: [
          { label: "Activities", href: "part-3.html" },
          { label: "Photos", href: "part-1.html" },
          { label: "Student Reports", href: "part-4.html" }
        ]
      },
      {
        label: "Digitalized Lab Course",
        children: [
          {
            label: "Hemostasis Training Simulation",
            href: "part-2.html",
            children: [
              { label: "Unity Play", href: "part-2.html" },
              { label: "Demo Video", href: "hemostasis-demo-video.html", locked: true },
              { label: "Manual PT-INR Testing Procedure", locked: true },
              { label: "Practice Questions", locked: true }
            ]
          },
          {
            label: "Hematology",
            children: [
              {
                label: "Learning Resources",
                children: [
                  { label: "Videos" },
                  { label: "Presentations & Wall Chart", href: "hematology-presentations.html" },
                  { label: "Blood Cell Atlas" },
                  { label: "CellaVision", href: "hematology-cellavision.html" }
                ]
              },
              {
                label: "CellaVision Practice Quiz",
                children: [
                  { label: "Normal" },
                  { label: "Disease" }
                ]
              },
              { label: "Pentra", href: "part-22.html" },
              { label: "Sysmex" }
            ]
          },
          {
            label: "Immunology Lab Course",
            href: "part-21.html",
            children: [
              { label: "Hemagglutination", href: "part-21.html" },
              { label: "ELISA – Treponema pallidum IgM", href: "part-24.html" },
              { label: "PBMC Isolation", href: "part-25.html" }
            ]
          },
          {
            label: "A Beginner's Guide to Other Lab Courses",
            children: [
              { label: "Cell Culture" },
              { label: "Gene Expression" },
              { label: "Histology", href: "part-23.html" }
            ]
          }
        ]
      }
    ]
  },
  {
    label: "Aquaculture",
    children: [
      { label: "General Information" },
      { label: "Student/Employer Exchange" },
      { label: "Digitalized Lab Course" }
    ]
  }
];

(function () {
  const PLACEHOLDER_PAGE = "coming-soon.html";

  const slug = (s) =>
    s.toLowerCase().replace(/&/g, "and").replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");

  // Give every item an id, its parent chain, and a link for unfinished leaves.
  (function prepare(items, parents) {
    items.forEach((item) => {
      item.parents = parents;
      item.id = parents.map((p) => slug(p.label)).concat(slug(item.label)).join("--");
      if (!item.href && !item.children) {
        item.placeholder = true;
        item.href = PLACEHOLDER_PAGE + "?p=" + encodeURIComponent(item.id);
      }
      if (item.children) prepare(item.children, parents.concat(item));
    });
  })(NAV, []);

  const all = [];
  (function flatten(items) {
    items.forEach((i) => { all.push(i); if (i.children) flatten(i.children); });
  })(NAV);

  // ---- Which item is the current page? ----
  const file = (location.pathname.split("/").pop() || "index.html").toLowerCase();
  const params = new URLSearchParams(location.search);
  // Several items may point to the same page (e.g. Home and BLS › General Information).
  let matches;
  if (file === PLACEHOLDER_PAGE) {
    matches = all.filter((i) => i.id === params.get("p"));
  } else {
    matches = all.filter((i) => !i.placeholder && i.href && i.href.toLowerCase() === file);
  }
  // Within one branch only the deepest match counts (e.g. "Unity Play", not its parent).
  matches = matches.filter((m) => !matches.some((o) => o.parents.includes(m)));
  const currentItems = new Set(matches);
  // The breadcrumb follows the deepest match.
  const current = matches.reduce((a, b) => (!a || b.parents.length > a.parents.length ? b : a), null);
  const activeIds = new Set();
  matches.forEach((m) => m.parents.concat(m).forEach((i) => activeIds.add(i.id)));

  // ---- Build the menu ----
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");

  function renderItem(item, depth) {
    const hasKids = !!item.children;
    // Top-level programmes (BLS, Aquaculture) are headings whose sections are always listed.
    if (depth === 0 && hasKids) {
      return '<li class="nav-group' + (activeIds.has(item.id) ? " active" : "") + '">' +
        '<div class="nav-group-title">' + esc(item.label) + "</div>" +
        '<ul class="nav-sub depth-1">' + item.children.map((c) => renderItem(c, 1)).join("") + "</ul></li>";
    }
    const cls = [
      hasKids ? "has-sub" : "",
      activeIds.has(item.id) ? "active" : "",
      currentItems.has(item) ? "current" : ""
    ].join(" ").trim();
    const tags =
      (item.locked ? '<span class="nav-tag lock" title="Limited access">🔒</span>' : "") +
      (item.placeholder ? '<span class="nav-tag soon">Soon</span>' : "");
    const text = '<span class="nav-label">' + esc(item.label) + "</span>" + tags;
    const head = item.href
      ? '<a class="nav-link" href="' + item.href + '">' + text + "</a>"
      : '<span class="nav-link" tabindex="0">' + text + "</span>";
    const toggle = hasKids
      ? '<button class="nav-toggle" type="button" aria-label="Show sub-menu" aria-expanded="false"></button>'
      : "";
    const sub = hasKids
      ? '<ul class="nav-sub depth-' + (depth + 1) + '">' +
        item.children.map((c) => renderItem(c, depth + 1)).join("") + "</ul>"
      : "";
    return '<li class="' + cls + '"><div class="nav-row">' + head + toggle + "</div>" + sub + "</li>";
  }

  const header = document.getElementById("site-nav");
  if (!header) return;
  header.className = "site-sidebar";
  header.innerHTML =
    '<div class="sb-header">' +
      '<a class="sb-brand" href="index.html">' +
        '<span class="sb-title">DTLab UTFORSK Partnership Program</span>' +
        '<span class="sb-subtitle">Department of Biological Sciences Ålesund</span>' +
      "</a>" +
      '<button class="nav-burger" type="button" aria-label="Menu" aria-expanded="false"><span></span></button>' +
    "</div>" +
    '<nav aria-label="Site"><ul class="nav-menu depth-0">' + NAV.map((i) => renderItem(i, 0)).join("") + "</ul></nav>";

  // ---- Burger (mobile) and click-to-open/close (all screens) ----
  const burger = header.querySelector(".nav-burger");
  burger.addEventListener("click", () => {
    const open = header.classList.toggle("menu-open");
    burger.setAttribute("aria-expanded", open);
  });
  header.querySelectorAll(".nav-toggle").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      // Clicking the arrow opens the list underneath; clicking again closes it.
      const li = btn.closest("li");
      const open = li.classList.toggle("open");
      btn.setAttribute("aria-expanded", open);
    });
  });
  // Items with sub-menus but no page of their own: clicking the name also unfolds them.
  header.querySelectorAll("li.has-sub > .nav-row > span.nav-link").forEach((label) => {
    label.addEventListener("click", () => label.parentNode.querySelector(".nav-toggle").click());
  });
  // Keep the branch that holds the current page unfolded.
  header.querySelectorAll("li.active.has-sub").forEach((li) => li.classList.add("open"));

  // ---- Breadcrumb at the top of the page content ----
  document.addEventListener("DOMContentLoaded", () => {
    const main = document.querySelector("main");
    if (!main || !current || current.href === "index.html") return;
    const trail = current.parents.concat(current);
    const crumbs = trail.map((i, n) => {
      const last = n === trail.length - 1;
      return last || !i.href || i.placeholder
        ? '<span' + (last ? ' aria-current="page"' : "") + ">" + esc(i.label) + "</span>"
        : '<a href="' + i.href + '">' + esc(i.label) + "</a>";
    });
    const nav = document.createElement("nav");
    nav.className = "breadcrumb";
    nav.setAttribute("aria-label", "Breadcrumb");
    nav.innerHTML = crumbs.join('<span class="sep">›</span>');
    main.prepend(nav);
  });

  // Expose for coming-soon.html
  window.SITE_NAV = { current, all };
})();
