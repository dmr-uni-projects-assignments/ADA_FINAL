/**
 * Synchronized SVG Gantt Timeline & CPU Heat Curve Renderer.
 * Both panels share the exact horizontal time axis t in [0, T] and synchronized vertical crosshair.
 */
(function () {
  const SVG_NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs = {}, textContent = null) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      node.setAttribute(k, String(v));
    }
    if (textContent !== null) {
      node.textContent = textContent;
    }
    return node;
  }

  function classifyStep(step, jobMap) {
    if (step.action === "IDLE") {
      return {
        color: "#3b82f6",
        stroke: "#60a5fa",
        label: "IDLE Cooldown",
        deltaH: 0,
      };
    }
    const id = parseInt(step.action.split("_")[1], 10);
    const job = jobMap.get(id);
    const dh = job ? job.delta_h : step.heat_after - step.heat_before;
    if (dh >= 15) {
      return {
        color: "#ef4444",
        stroke: "#f87171",
        label: job && job.name ? job.name : step.action,
        deltaH: dh,
      };
    }
    return {
      color: "#64748b",
      stroke: "#94a3b8",
      label: job && job.name ? job.name : step.action,
      deltaH: dh,
    };
  }

  window.renderWindJobCharts = function renderWindJobCharts({
    container,
    readoutEl,
    timeline,
    jobs,
    T,
    alpha,
  }) {
    container.innerHTML = "";
    const jobMap = new Map(jobs.map((j) => [j.id, j]));

    const width = Math.max(860, container.clientWidth || 960);
    const marginLeft = 58;
    const marginRight = 26;
    const plotWidth = width - marginLeft - marginRight;

    const ganttTop = 18;
    const ganttHeight = 76;
    const gapBetween = 34;
    const heatTop = ganttTop + ganttHeight + gapBetween;
    const heatHeight = 190;
    const bottomMargin = 34;
    const totalHeight = heatTop + heatHeight + bottomMargin;

    const horizon = Math.max(1, T);
    const xOf = (t) => marginLeft + (t / horizon) * plotWidth;

    const tempMin = 35;
    const tempMax = 105;
    const yOfTemp = (temp) =>
      heatTop + heatHeight - ((temp - tempMin) / (tempMax - tempMin)) * heatHeight;

    const svg = el("svg", {
      viewBox: `0 0 ${width} ${totalHeight}`,
      width: "100%",
      height: totalHeight,
    });

    const defs = el("defs");
    const grad = el("linearGradient", { id: "heatAreaGrad", x1: "0", y1: "0", x2: "0", y2: "1" });
    grad.appendChild(el("stop", { offset: "0%", "stop-color": "#ef4444", "stop-opacity": "0.35" }));
    grad.appendChild(el("stop", { offset: "100%", "stop-color": "#38bdf8", "stop-opacity": "0.04" }));
    defs.appendChild(grad);
    svg.appendChild(defs);

    svg.appendChild(
      el("rect", {
        x: marginLeft,
        y: ganttTop,
        width: plotWidth,
        height: ganttHeight,
        rx: 6,
        fill: "#090f1d",
        stroke: "#1e293b",
      })
    );
    svg.appendChild(
      el("rect", {
        x: marginLeft,
        y: heatTop,
        width: plotWidth,
        height: heatHeight,
        rx: 6,
        fill: "#090f1d",
        stroke: "#1e293b",
      })
    );

    svg.appendChild(
      el(
        "text",
        {
          x: 10,
          y: ganttTop + ganttHeight / 2 + 4,
          fill: "#94a3b8",
          "font-size": "11",
          "font-family": "JetBrains Mono, ui-monospace, monospace",
        },
        "GANTT"
      )
    );
    svg.appendChild(
      el(
        "text",
        {
          x: 10,
          y: heatTop + heatHeight / 2 + 4,
          fill: "#94a3b8",
          "font-size": "11",
          "font-family": "JetBrains Mono, ui-monospace, monospace",
        },
        "TEMP °C"
      )
    );

    const tickStep = horizon <= 30 ? 2 : horizon <= 60 ? 5 : 10;
    for (let t = 0; t <= horizon; t += tickStep) {
      const x = xOf(t);
      svg.appendChild(
        el("line", {
          x1: x,
          y1: ganttTop,
          x2: x,
          y2: heatTop + heatHeight,
          stroke: "#1e293b",
          "stroke-width": "1",
          "stroke-dasharray": t === 0 || t === horizon ? "none" : "2,3",
        })
      );
      svg.appendChild(
        el(
          "text",
          {
            x,
            y: heatTop + heatHeight + 18,
            fill: "#64748b",
            "font-size": "10",
            "font-family": "JetBrains Mono, ui-monospace, monospace",
            "text-anchor": "middle",
          },
          `t=${t}`
        )
      );
    }

    [40, 60, 80, 100].forEach((tempVal) => {
      const y = yOfTemp(tempVal);
      const isCeiling = tempVal === 100;
      const isAmbient = tempVal === 40;
      svg.appendChild(
        el("line", {
          x1: marginLeft,
          y1: y,
          x2: marginLeft + plotWidth,
          y2: y,
          stroke: isCeiling ? "#ef4444" : isAmbient ? "#38bdf8" : "#1e293b",
          "stroke-width": isCeiling ? "1.75" : isAmbient ? "1.25" : "1",
          "stroke-dasharray": isCeiling ? "6,4" : isAmbient ? "4,4" : "2,3",
        })
      );
      svg.appendChild(
        el(
          "text",
          {
            x: marginLeft - 8,
            y: y + 3.5,
            fill: isCeiling ? "#f87171" : isAmbient ? "#38bdf8" : "#64748b",
            "font-size": "10",
            "font-weight": isCeiling ? "700" : "400",
            "font-family": "JetBrains Mono, ui-monospace, monospace",
            "text-anchor": "end",
          },
          `${tempVal}°`
        )
      );
    });

    svg.appendChild(
      el(
        "text",
        {
          x: marginLeft + plotWidth - 6,
          y: yOfTemp(100) - 5,
          fill: "#f87171",
          "font-size": "10",
          "font-weight": "600",
          "font-family": "JetBrains Mono, ui-monospace, monospace",
          "text-anchor": "end",
        },
        "H_max = 100°C CEILING"
      )
    );
    svg.appendChild(
      el(
        "text",
        {
          x: marginLeft + plotWidth - 6,
          y: yOfTemp(40) - 5,
          fill: "#38bdf8",
          "font-size": "10",
          "font-family": "JetBrains Mono, ui-monospace, monospace",
          "text-anchor": "end",
        },
        "H_ambient = 40°C"
      )
    );

    const blockRects = [];
    timeline.forEach((step) => {
      const meta = classifyStep(step, jobMap);
      const x1 = xOf(step.start_t);
      const x2 = xOf(step.end_t);
      const w = Math.max(2, x2 - x1 - 1.5);
      const rect = el("rect", {
        x: x1 + 0.75,
        y: ganttTop + 10,
        width: w,
        height: ganttHeight - 20,
        rx: 4,
        fill: meta.color,
        "fill-opacity": step.action === "IDLE" ? "0.78" : "0.9",
        stroke: meta.stroke,
        "stroke-width": "1",
      });
      svg.appendChild(rect);
      blockRects.push({ step, meta, rect });

      if (w >= 34) {
        svg.appendChild(
          el(
            "text",
            {
              x: x1 + w / 2,
              y: ganttTop + ganttHeight / 2 - 2,
              fill: "#ffffff",
              "font-size": "10",
              "font-weight": "700",
              "font-family": "JetBrains Mono, ui-monospace, monospace",
              "text-anchor": "middle",
            },
            step.action
          )
        );
      }
      if (w >= 46) {
        const subText =
          step.action === "IDLE"
            ? `${step.heat_before}->${step.heat_after}°`
            : `+${step.value} | ${meta.deltaH >= 0 ? "+" : ""}${meta.deltaH}°`;
        svg.appendChild(
          el(
            "text",
            {
              x: x1 + w / 2,
              y: ganttTop + ganttHeight / 2 + 11,
              fill: "#f1f5f9",
              "font-size": "9",
              "font-family": "JetBrains Mono, ui-monospace, monospace",
              "text-anchor": "middle",
            },
            subText
          )
        );
      }
    });

    const points = [{ t: 0, h: 40, step: null }];
    timeline.forEach((step) => {
      points.push({ t: step.end_t, h: step.heat_after, step });
    });

    if (points.length > 1) {
      const polyCoords = points.map((p) => `${xOf(p.t)},${yOfTemp(p.h)}`).join(" ");
      const areaCoords =
        `${xOf(points[0].t)},${yOfTemp(40)} ` +
        polyCoords +
        ` ${xOf(points[points.length - 1].t)},${yOfTemp(40)}`;

      svg.appendChild(
        el("polygon", {
          points: areaCoords,
          fill: "url(#heatAreaGrad)",
        })
      );
      svg.appendChild(
        el("polyline", {
          points: polyCoords,
          fill: "none",
          stroke: "#f97316",
          "stroke-width": "2.4",
          "stroke-linejoin": "round",
        })
      );

      points.forEach((p) => {
        const isHot = p.h >= 90;
        svg.appendChild(
          el("circle", {
            cx: xOf(p.t),
            cy: yOfTemp(p.h),
            r: isHot ? "4.2" : "3.2",
            fill: isHot ? "#ef4444" : "#fb923c",
            stroke: "#090d16",
            "stroke-width": "1.2",
          })
        );
      });
    }

    const crosshair = el("line", {
      x1: marginLeft,
      y1: ganttTop,
      x2: marginLeft,
      y2: heatTop + heatHeight,
      stroke: "#38bdf8",
      "stroke-width": "1.5",
      "stroke-dasharray": "3,3",
      visibility: "hidden",
    });
    const heatFocusDot = el("circle", {
      cx: marginLeft,
      cy: yOfTemp(40),
      r: "6",
      fill: "none",
      stroke: "#38bdf8",
      "stroke-width": "2",
      visibility: "hidden",
    });
    svg.appendChild(crosshair);
    svg.appendChild(heatFocusDot);

    const overlay = el("rect", {
      x: marginLeft,
      y: ganttTop,
      width: plotWidth,
      height: heatTop + heatHeight - ganttTop,
      fill: "transparent",
      style: "cursor: crosshair",
    });

    overlay.addEventListener("mousemove", (evt) => {
      const rect = svg.getBoundingClientRect();
      const scaleX = width / rect.width;
      const mouseX = (evt.clientX - rect.left) * scaleX;
      const clampedX = Math.max(marginLeft, Math.min(marginLeft + plotWidth, mouseX));
      const hoverT = ((clampedX - marginLeft) / plotWidth) * horizon;

      crosshair.setAttribute("x1", clampedX);
      crosshair.setAttribute("x2", clampedX);
      crosshair.setAttribute("visibility", "visible");

      const active = timeline.find((s) => hoverT >= s.start_t && hoverT <= s.end_t);
      blockRects.forEach(({ step, rect: bRect }) => {
        bRect.setAttribute("stroke-width", active && active.step === step.step ? "2.4" : "1");
      });

      if (active) {
        const meta = classifyStep(active, jobMap);
        const ratio = (hoverT - active.start_t) / Math.max(1, active.end_t - active.start_t);
        const interpH = active.heat_before + ratio * (active.heat_after - active.heat_before);
        heatFocusDot.setAttribute("cx", clampedX);
        heatFocusDot.setAttribute("cy", yOfTemp(interpH));
        heatFocusDot.setAttribute("visibility", "visible");

        const cooledFloor = Math.floor(Math.round(active.heat_before * (1 - alpha) * 1e9) / 1e9);
        const tempClass = active.heat_after >= 90 ? "text-rose" : "text-amber";
        readoutEl.innerHTML = `
          <span class="text-sky">[t=${active.start_t}→${active.end_t}] ${active.action} (${meta.label})</span>
          <span>Score: <strong class="text-emerald">+${active.value}</strong> | Temp: <strong>${active.heat_before}°C</strong> → cooled ${cooledFloor}°C (${meta.deltaH >= 0 ? "+" : ""}${meta.deltaH}°C) → <strong class="${tempClass}">${active.heat_after}°C</strong></span>
        `;
      } else {
        heatFocusDot.setAttribute("visibility", "hidden");
        readoutEl.innerHTML = `
          <span class="muted">t = ${hoverT.toFixed(1)} (Unscheduled horizon window)</span>
          <span class="muted">H_ambient = 40°C | H_max = 100°C</span>
        `;
      }
    });

    overlay.addEventListener("mouseleave", () => {
      crosshair.setAttribute("visibility", "hidden");
      heatFocusDot.setAttribute("visibility", "hidden");
      blockRects.forEach(({ rect: bRect }) => bRect.setAttribute("stroke-width", "1"));
      readoutEl.innerHTML = `
        <span>Move cursor over chart to inspect step telemetry</span>
        <span class="muted">H<sub>ambient</sub> = 40&deg;C | H<sub>max</sub> = 100&deg;C</span>
      `;
    });

    svg.appendChild(overlay);
    container.appendChild(svg);
  };
})();
