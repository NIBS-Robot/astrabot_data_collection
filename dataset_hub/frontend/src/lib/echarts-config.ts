/**
 * ECharts configuration and theme setup
 * Feature: 001-responsive-dataset-view
 * Based on: specs/001-responsive-dataset-view/data-model.md
 */

import type { EChartsOption } from 'echarts';
import { PLOT_COLORS } from '@/types/charts';

// ============================================================================
// Theme Configuration
// ============================================================================

/**
 * Default theme for ECharts
 * Matches the application's design system
 */
export const DEFAULT_THEME = 'light';

/**
 * Chart color palette (exported from types for consistency)
 */
export { PLOT_COLORS };

// ============================================================================
// Performance Configuration
// ============================================================================

/**
 * Default performance settings for large datasets
 */
export const DEFAULT_PERFORMANCE_CONFIG = {
  enableLargeMode: true,
  largeThreshold: 2000,
  samplingAlgorithm: 'lttb' as const,
};

/**
 * Check if dataset should use large mode optimization
 */
export function shouldUseLargeMode(dataPointCount: number): boolean {
  return dataPointCount > DEFAULT_PERFORMANCE_CONFIG.largeThreshold;
}

// ============================================================================
// Base Chart Options
// ============================================================================

/**
 * Create base ECharts options with common configuration
 *
 * @param options - Partial ECharts options to merge with defaults
 * @returns Complete ECharts options object
 */
export function createBaseChartOptions(options: Partial<EChartsOption> = {}): EChartsOption {
  return {
    // Animation settings
    animation: true,
    animationDuration: 300,
    animationEasing: 'cubicOut',

    // Grid layout
    grid: {
      left: '3%',
      right: '4%',
      bottom: '15%',
      top: '10%',
      containLabel: true,
    },

    // Tooltip configuration
    tooltip: {
      trigger: 'axis',
      axisPointer: {
        type: 'cross',
        label: {
          backgroundColor: '#6a7985',
        },
      },
      backgroundColor: 'rgba(255, 255, 255, 0.95)',
      borderColor: '#ccc',
      borderWidth: 1,
      textStyle: {
        color: '#333',
      },
    },

    // Legend configuration
    legend: {
      type: 'scroll',
      orient: 'horizontal',
      bottom: 0,
      textStyle: {
        fontSize: 12,
      },
    },

    // Toolbox configuration
    toolbox: {
      feature: {
        dataZoom: {
          yAxisIndex: 'none',
        },
        restore: {},
        saveAsImage: {
          pixelRatio: 2,
        },
      },
    },

    // Color palette
    color: [...PLOT_COLORS],

    // Merge custom options
    ...options,
  };
}

// ============================================================================
// DataZoom Configuration
// ============================================================================

/**
 * Create dataZoom configuration for zoom/pan controls
 *
 * @param options - Custom dataZoom options
 * @returns Array of dataZoom configurations
 */
export function createDataZoomConfig(
  options: {
    startPercent?: number;
    endPercent?: number;
    enableMouseWheel?: boolean;
    enableTouch?: boolean;
  } = {}
): EChartsOption['dataZoom'] {
  const {
    startPercent = 0,
    endPercent = 100,
    enableMouseWheel = true,
    enableTouch = true,
  } = options;

  return [
    // Inside zoom (mouse wheel + drag)
    {
      type: 'inside',
      xAxisIndex: 0,
      start: startPercent,
      end: endPercent,
      zoomOnMouseWheel: enableMouseWheel,
      moveOnMouseMove: true,
      preventDefaultMouseMove: false,
      // Touch gesture support
      zoomLock: false,
      disabled: !enableTouch,
    },
    // Slider zoom control
    {
      type: 'slider',
      xAxisIndex: 0,
      start: startPercent,
      end: endPercent,
      bottom: '5%',
      height: 20,
      handleSize: '80%',
      handleStyle: {
        color: '#5470c6',
      },
      textStyle: {
        color: '#333',
      },
    },
  ];
}

// ============================================================================
// Axis Configuration
// ============================================================================

/**
 * Create X-axis configuration for time-series data
 *
 * @param options - Custom axis options
 * @returns X-axis configuration
 */
export function createXAxisConfig(
  options: {
    name?: string;
    nameGap?: number;
    min?: number;
    max?: number;
  } = {}
): EChartsOption['xAxis'] {
  return {
    type: 'value',
    name: options.name || 'Frame',
    nameLocation: 'middle',
    nameGap: options.nameGap || 30,
    nameTextStyle: {
      fontSize: 12,
      fontWeight: 'bold',
    },
    min: options.min,
    max: options.max,
    axisLine: {
      lineStyle: {
        color: '#333',
      },
    },
  };
}

/**
 * Create Y-axis configuration for data values
 *
 * @param options - Custom axis options
 * @returns Y-axis configuration
 */
export function createYAxisConfig(
  options: {
    name?: string;
    scale?: boolean;
  } = {}
): EChartsOption['yAxis'] {
  return {
    type: 'value',
    name: options.name || 'Value',
    scale: options.scale !== false, // Auto-scale to data range by default
    nameTextStyle: {
      fontSize: 12,
      fontWeight: 'bold',
    },
    axisLine: {
      lineStyle: {
        color: '#333',
      },
    },
    splitLine: {
      lineStyle: {
        type: 'dashed',
        color: '#ddd',
      },
    },
  };
}

// ============================================================================
// Series Configuration
// ============================================================================

/**
 * Create series configuration for line chart
 *
 * @param name - Series name
 * @param data - Data points [[x, y], ...]
 * @param options - Additional series options
 * @returns Series configuration
 */
export function createLineSeriesConfig(
  name: string,
  data: Array<[number, number]>,
  options: {
    color?: string;
    lineWidth?: number;
    showSymbol?: boolean;
    enableLargeMode?: boolean;
    samplingAlgorithm?: 'lttb' | 'average' | 'min' | 'max';
  } = {}
): Record<string, unknown> {
  const useLargeMode = options.enableLargeMode ?? shouldUseLargeMode(data.length);

  return {
    name,
    type: 'line',
    data,
    // Performance optimization
    ...(useLargeMode && {
      large: true,
      largeThreshold: DEFAULT_PERFORMANCE_CONFIG.largeThreshold,
    }),
    sampling: options.samplingAlgorithm || DEFAULT_PERFORMANCE_CONFIG.samplingAlgorithm,
    // Visual styling
    symbolSize: options.showSymbol ? 4 : 0,
    lineStyle: {
      width: options.lineWidth || 2,
      color: options.color,
    },
    emphasis: {
      focus: 'series',
    },
  };
}

/**
 * Create multiple series configurations from column data
 *
 * @param columns - Array of column names
 * @param dataMap - Map of column name to data points
 * @param options - Additional options
 * @returns Array of series configurations
 */
export function createMultipleSeriesConfig(
  columns: string[],
  dataMap: Record<string, Array<[number, number]>>,
  options: {
    enableLargeMode?: boolean;
    samplingAlgorithm?: 'lttb' | 'average' | 'min' | 'max';
  } = {}
): Array<EChartsOption['series']> {
  return columns.map((columnName, index) => {
    const data = dataMap[columnName] || [];
    const color = PLOT_COLORS[index % PLOT_COLORS.length];

    return createLineSeriesConfig(columnName, data, {
      color,
      enableLargeMode: options.enableLargeMode,
      samplingAlgorithm: options.samplingAlgorithm,
    });
  });
}

// ============================================================================
// Responsive Configuration
// ============================================================================

/**
 * Get chart height based on container and breakpoint
 *
 * @param breakpoint - Current responsive breakpoint
 * @param customHeight - Optional custom height
 * @returns Chart height in pixels or CSS string
 */
export function getResponsiveChartHeight(
  breakpoint: 'mobile' | 'tablet' | 'desktop',
  customHeight?: number | string
): number | string {
  if (customHeight) {
    return customHeight;
  }

  // Default heights per breakpoint
  switch (breakpoint) {
    case 'mobile':
      return 300;
    case 'tablet':
      return 400;
    case 'desktop':
      return 500;
  }
}

// ============================================================================
// Utility Functions
// ============================================================================

/**
 * Calculate zoom level from viewport range
 *
 * @param visibleFrames - Number of visible frames
 * @param totalFrames - Total number of frames
 * @returns Zoom level (1.0 = full view, >1.0 = zoomed in)
 */
export function calculateZoomLevel(visibleFrames: number, totalFrames: number): number {
  if (totalFrames === 0) return 1.0;
  return totalFrames / visibleFrames;
}

/**
 * Calculate visible percentage from frame range
 *
 * @param startFrame - Start frame
 * @param endFrame - End frame
 * @param totalFrames - Total frames
 * @returns Percentage of visible data (0-100)
 */
export function calculateVisiblePercentage(
  startFrame: number,
  endFrame: number,
  totalFrames: number
): number {
  if (totalFrames === 0) return 100;
  return ((endFrame - startFrame) / totalFrames) * 100;
}

/**
 * Validate viewport bounds
 *
 * @param startFrame - Start frame
 * @param endFrame - End frame
 * @param totalFrames - Total frames
 * @returns Validated and constrained viewport bounds
 */
export function validateViewportBounds(
  startFrame: number,
  endFrame: number,
  totalFrames: number
): { startFrame: number; endFrame: number } {
  // Ensure bounds are valid
  const validStart = Math.max(0, Math.min(startFrame, totalFrames));
  const validEnd = Math.max(validStart + 10, Math.min(endFrame, totalFrames)); // Minimum 10 frames visible

  return {
    startFrame: validStart,
    endFrame: validEnd,
  };
}
