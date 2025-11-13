/**
 * Performance monitoring utilities
 * Feature: 001-responsive-dataset-view
 * Implements: T009 - Performance marks for chart rendering metrics
 */

/**
 * Performance mark prefixes for different operations
 */
export const PERFORMANCE_MARKS = {
  CHART_RENDER_START: 'chart-render-start',
  CHART_RENDER_END: 'chart-render-end',
  CHART_ZOOM_START: 'chart-zoom-start',
  CHART_ZOOM_END: 'chart-zoom-end',
  CHART_PAN_START: 'chart-pan-start',
  CHART_PAN_END: 'chart-pan-end',
  COLUMN_TOGGLE_START: 'column-toggle-start',
  COLUMN_TOGGLE_END: 'column-toggle-end',
  LAYOUT_TRANSITION_START: 'layout-transition-start',
  LAYOUT_TRANSITION_END: 'layout-transition-end',
} as const;

/**
 * Performance measure names
 */
export const PERFORMANCE_MEASURES = {
  CHART_RENDER: 'chart-render',
  CHART_ZOOM: 'chart-zoom',
  CHART_PAN: 'chart-pan',
  COLUMN_TOGGLE: 'column-toggle',
  LAYOUT_TRANSITION: 'layout-transition',
} as const;

/**
 * Performance thresholds (in milliseconds)
 * Based on spec.md success criteria
 */
export const PERFORMANCE_THRESHOLDS = {
  CHART_RENDER: 500,        // SC-005: <500ms for 100k points
  CHART_ZOOM: 100,          // Research: <100ms zoom operation
  CHART_PAN: 100,           // Research: <100ms pan operation
  COLUMN_TOGGLE: 200,       // Research: <200ms column toggle
  LAYOUT_TRANSITION: 100,   // SC-002: <100ms layout adaptation
} as const;

/**
 * Check if Performance API is available
 */
function isPerformanceAvailable(): boolean {
  return typeof window !== 'undefined' && 'performance' in window;
}

/**
 * Start a performance mark
 *
 * @param name - Performance mark name
 * @param detail - Optional additional data
 */
export function startMark(name: string, detail?: Record<string, unknown>): void {
  if (!isPerformanceAvailable()) return;

  try {
    performance.mark(name, detail ? { detail } : undefined);
  } catch (error) {
    console.warn('Failed to create performance mark:', error);
  }
}

/**
 * End a performance mark and create a measure
 *
 * @param measureName - Name for the measure
 * @param startMarkName - Name of the start mark
 * @param endMarkName - Name of the end mark
 * @returns Measure entry or null if unavailable
 */
export function endMark(
  measureName: string,
  startMarkName: string,
  endMarkName: string
): PerformanceMeasure | null {
  if (!isPerformanceAvailable()) return null;

  try {
    // Create end mark
    performance.mark(endMarkName);

    // Create measure between start and end
    performance.measure(measureName, startMarkName, endMarkName);

    // Get the measure
    const measures = performance.getEntriesByName(measureName, 'measure');
    const measure = measures[measures.length - 1] as PerformanceMeasure;

    return measure;
  } catch (error) {
    console.warn('Failed to create performance measure:', error);
    return null;
  }
}

/**
 * Get a performance measure by name
 *
 * @param name - Measure name
 * @returns Measure entry or null
 */
export function getMeasure(name: string): PerformanceMeasure | null {
  if (!isPerformanceAvailable()) return null;

  try {
    const measures = performance.getEntriesByName(name, 'measure');
    return (measures[measures.length - 1] as PerformanceMeasure) || null;
  } catch (error) {
    console.warn('Failed to get performance measure:', error);
    return null;
  }
}

/**
 * Get all measures
 *
 * @returns Array of all performance measures
 */
export function getAllMeasures(): PerformanceMeasure[] {
  if (!isPerformanceAvailable()) return [];

  try {
    return performance.getEntriesByType('measure') as PerformanceMeasure[];
  } catch (error) {
    console.warn('Failed to get performance measures:', error);
    return [];
  }
}

/**
 * Clear performance marks and measures
 *
 * @param name - Optional specific name to clear
 */
export function clearPerformance(name?: string): void {
  if (!isPerformanceAvailable()) return;

  try {
    if (name) {
      performance.clearMarks(name);
      performance.clearMeasures(name);
    } else {
      performance.clearMarks();
      performance.clearMeasures();
    }
  } catch (error) {
    console.warn('Failed to clear performance data:', error);
  }
}

/**
 * Check if a measure exceeds the threshold
 *
 * @param measureName - Name of the measure
 * @param threshold - Threshold in milliseconds
 * @returns True if measure exceeds threshold
 */
export function exceedsThreshold(measureName: string, threshold: number): boolean {
  const measure = getMeasure(measureName);
  if (!measure) return false;

  return measure.duration > threshold;
}

/**
 * Log performance metrics to console (development only)
 *
 * @param measureName - Name of the measure to log
 * @param threshold - Optional threshold to check against
 */
export function logPerformance(measureName: string, threshold?: number): void {
  if (process.env.NODE_ENV !== 'development') return;

  const measure = getMeasure(measureName);
  if (!measure) {
    console.warn(`No performance measure found for: ${measureName}`);
    return;
  }

  const duration = Math.round(measure.duration);
  const thresholdText = threshold ? ` (threshold: ${threshold}ms)` : '';
  const exceedsText = threshold && duration > threshold ? ' ⚠️ EXCEEDS THRESHOLD' : ' ✓';

  console.log(
    `Performance [${measureName}]: ${duration}ms${thresholdText}${exceedsText}`
  );
}

/**
 * Measure chart render performance
 * Helper function for chart rendering operations
 */
export function measureChartRender(): {
  start: () => void;
  end: () => number | null;
} {
  return {
    start: () => {
      startMark(PERFORMANCE_MARKS.CHART_RENDER_START);
    },
    end: () => {
      const measure = endMark(
        PERFORMANCE_MEASURES.CHART_RENDER,
        PERFORMANCE_MARKS.CHART_RENDER_START,
        PERFORMANCE_MARKS.CHART_RENDER_END
      );

      if (measure) {
        logPerformance(
          PERFORMANCE_MEASURES.CHART_RENDER,
          PERFORMANCE_THRESHOLDS.CHART_RENDER
        );
        return measure.duration;
      }

      return null;
    },
  };
}

/**
 * Measure zoom operation performance
 */
export function measureChartZoom(): {
  start: () => void;
  end: () => number | null;
} {
  return {
    start: () => {
      startMark(PERFORMANCE_MARKS.CHART_ZOOM_START);
    },
    end: () => {
      const measure = endMark(
        PERFORMANCE_MEASURES.CHART_ZOOM,
        PERFORMANCE_MARKS.CHART_ZOOM_START,
        PERFORMANCE_MARKS.CHART_ZOOM_END
      );

      if (measure) {
        logPerformance(
          PERFORMANCE_MEASURES.CHART_ZOOM,
          PERFORMANCE_THRESHOLDS.CHART_ZOOM
        );
        return measure.duration;
      }

      return null;
    },
  };
}

/**
 * Measure pan operation performance
 */
export function measureChartPan(): {
  start: () => void;
  end: () => number | null;
} {
  return {
    start: () => {
      startMark(PERFORMANCE_MARKS.CHART_PAN_START);
    },
    end: () => {
      const measure = endMark(
        PERFORMANCE_MEASURES.CHART_PAN,
        PERFORMANCE_MARKS.CHART_PAN_START,
        PERFORMANCE_MARKS.CHART_PAN_END
      );

      if (measure) {
        logPerformance(
          PERFORMANCE_MEASURES.CHART_PAN,
          PERFORMANCE_THRESHOLDS.CHART_PAN
        );
        return measure.duration;
      }

      return null;
    },
  };
}

/**
 * Measure column toggle performance
 */
export function measureColumnToggle(): {
  start: () => void;
  end: () => number | null;
} {
  return {
    start: () => {
      startMark(PERFORMANCE_MARKS.COLUMN_TOGGLE_START);
    },
    end: () => {
      const measure = endMark(
        PERFORMANCE_MEASURES.COLUMN_TOGGLE,
        PERFORMANCE_MARKS.COLUMN_TOGGLE_START,
        PERFORMANCE_MARKS.COLUMN_TOGGLE_END
      );

      if (measure) {
        logPerformance(
          PERFORMANCE_MEASURES.COLUMN_TOGGLE,
          PERFORMANCE_THRESHOLDS.COLUMN_TOGGLE
        );
        return measure.duration;
      }

      return null;
    },
  };
}

/**
 * Measure layout transition performance
 */
export function measureLayoutTransition(): {
  start: () => void;
  end: () => number | null;
} {
  return {
    start: () => {
      startMark(PERFORMANCE_MARKS.LAYOUT_TRANSITION_START);
    },
    end: () => {
      const measure = endMark(
        PERFORMANCE_MEASURES.LAYOUT_TRANSITION,
        PERFORMANCE_MARKS.LAYOUT_TRANSITION_START,
        PERFORMANCE_MARKS.LAYOUT_TRANSITION_END
      );

      if (measure) {
        logPerformance(
          PERFORMANCE_MEASURES.LAYOUT_TRANSITION,
          PERFORMANCE_THRESHOLDS.LAYOUT_TRANSITION
        );
        return measure.duration;
      }

      return null;
    },
  };
}

/**
 * Get performance summary report
 *
 * @returns Object with all current performance metrics
 */
export function getPerformanceReport(): Record<string, number> {
  const measures = getAllMeasures();

  return measures.reduce((report, measure) => {
    report[measure.name] = Math.round(measure.duration);
    return report;
  }, {} as Record<string, number>);
}
