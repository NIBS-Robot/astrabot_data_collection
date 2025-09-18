'use client';

import { useState, useEffect, useMemo, useCallback } from 'react';
import { useParquetData } from '@/hooks/useParquetData';
import dynamic from 'next/dynamic';

// Dynamically import the time series plot component
const TimeSeriesPlot = dynamic(() => import('./TimeSeriesPlot'), {
  ssr: false,
  loading: () => <div className="text-center text-gray-500 py-8">Loading chart...</div>
});

interface ParquetDataVisualizationProps {
  url: string;
  currentFrame: number;
  totalFrames: number;
  effectiveStartFrame?: number;
  effectiveEndFrame?: number;
  onFrameChange: (frame: number) => void;
  datasetInfo?: import('@/types/api').DatasetInfo;
}

interface DataRow {
  [key: string]: unknown;
}

export default function ParquetDataVisualization({
  url,
  currentFrame,
  totalFrames,
  effectiveStartFrame = 0,
  effectiveEndFrame,
  onFrameChange: _onFrameChange, // eslint-disable-line @typescript-eslint/no-unused-vars
  datasetInfo
}: ParquetDataVisualizationProps) {
  const [viewMode, setViewMode] = useState<'plot' | 'table'>('plot');
  const [selectedPlotColumn, setSelectedPlotColumn] = useState<string>('');
  const [preprocessMode, setPreprocessMode] = useState<'raw' | 'diff' | 'normalize' | 'detrend'>('raw');

  // Calculate how much data we need based on effective range
  const effectiveEndFrameValue = effectiveEndFrame ?? (effectiveStartFrame + totalFrames - 1);
  const maxRowsNeeded = effectiveEndFrameValue + 1; // +1 because frame indices are 0-based

  const { data: rawData, metadata, loading, error, progress } = useParquetData({
    url,
    maxRows: Math.max(maxRowsNeeded, totalFrames * 2) // Load enough data for time-series
  });

  // Filter data to effective frame range once after loading
  const data = useMemo(() => {
    if (!rawData.length) return [];

    // Filter to effective frame range (inclusive)
    const startIndex = effectiveStartFrame;
    const endIndex = effectiveEndFrameValue + 1; // +1 because slice is exclusive of end
    return rawData.slice(startIndex, endIndex);
  }, [rawData, effectiveStartFrame, effectiveEndFrameValue]);

  // Get available feature columns from dataset info
  const availableFeatureColumns = useMemo(() => {
    if (!metadata?.columns) {
      return [];
    }

    let features: Record<string, unknown> | undefined;

    // Try to get features from structured info_meta_obj first
    if (datasetInfo?.info_meta_obj?.features) {
      features = datasetInfo.info_meta_obj.features;
    }
    // Fallback to raw info_meta if structured version failed validation
    else if (datasetInfo?.info_meta?.features && typeof datasetInfo.info_meta.features === 'object') {
      features = datasetInfo.info_meta.features as Record<string, unknown>;
    }

    if (!features) {
      console.warn('No features found in either info_meta_obj or info_meta, returning empty array');
      return []; // Force empty to show debug info
    }

    // Filter parquet columns to only include those that are keys in dataset features
    const featureKeys = Object.keys(features);

    const filtered = metadata.columns.filter(col => featureKeys.includes(col.name));

    return filtered;
  }, [metadata, datasetInfo]);

  // Auto-select first numeric column as default plot column
  useEffect(() => {
    if (availableFeatureColumns.length > 0 && !selectedPlotColumn) {
      // Get first numeric column (prefer non-arrays but allow them if no other options)
      const nonArrayColumns = availableFeatureColumns
        .filter(col => !col.type.includes('array') && !col.type.includes('list'));

      const firstColumn = nonArrayColumns.length > 0 ? nonArrayColumns[0] : availableFeatureColumns[0];

      if (firstColumn) {
        setSelectedPlotColumn(firstColumn.name);
      }
    }
  }, [availableFeatureColumns, selectedPlotColumn]);

  // Data preprocessing functions
  const preprocessData = useCallback((rawData: number[]): number[] => {
    if (rawData.length === 0) return rawData;

    switch (preprocessMode) {
      case 'diff':
        // First difference: y[i] = x[i] - x[i-1]
        return rawData.map((val, idx) => idx === 0 ? 0 : val - rawData[idx - 1]);

      case 'normalize':
        // Min-max normalization to [0, 1]
        const min = Math.min(...rawData.filter(v => !isNaN(v) && v !== null));
        const max = Math.max(...rawData.filter(v => !isNaN(v) && v !== null));
        const range = max - min;
        return range === 0 ? rawData.map(() => 0) : rawData.map(val => (val - min) / range);

      case 'detrend':
        // Remove linear trend using least squares
        const n = rawData.length;
        const sumX = (n * (n - 1)) / 2; // sum of 0,1,2,...,n-1
        const sumY = rawData.reduce((acc, val) => acc + val, 0);
        const sumXY = rawData.reduce((acc, val, idx) => acc + idx * val, 0);
        const sumX2 = (n * (n - 1) * (2 * n - 1)) / 6; // sum of 0²,1²,2²,...,(n-1)²

        const slope = (n * sumXY - sumX * sumY) / (n * sumX2 - sumX * sumX);
        const intercept = (sumY - slope * sumX) / n;

        return rawData.map((val, idx) => val - (slope * idx + intercept));

      case 'raw':
      default:
        return rawData;
    }
  }, [preprocessMode]);

  // Prepare time-series data and labels for plotting
  const { timeSeriesData, labels } = useMemo(() => {
    if (!data.length || !selectedPlotColumn) return { timeSeriesData: [], labels: [] };

    // Create time-series data array: [frame, value1, value2, ...]
    const plotData: Array<Array<number | null>> = [];
    const sampleValue = data[0]?.[selectedPlotColumn];
    const plotLabels = ['Frame'];

    // Determine labels based on data type and preprocessing
    const preprocessLabel = preprocessMode !== 'raw' ? `${preprocessMode}(${selectedPlotColumn})` : selectedPlotColumn;

    if (Array.isArray(sampleValue)) {
      // For arrays, create multiple series labels
      for (let i = 0; i < sampleValue.length; i++) {
        plotLabels.push(`${preprocessLabel}[${i}]`);
      }
    } else {
      plotLabels.push(preprocessLabel);
    }

    // Extract raw numerical data first
    const rawDataPoints: Array<Array<number>> = [];
    for (let i = 0; i < data.length; i++) {
      const row = data[i];
      if (selectedPlotColumn && row[selectedPlotColumn] !== undefined) {
        const value = row[selectedPlotColumn];
        if (Array.isArray(value)) {
          const arrayValues = value.map((v) => Number(v)).filter(v => !isNaN(v));
          rawDataPoints.push(arrayValues);
        } else {
          const numValue = Number(value);
          rawDataPoints.push(isNaN(numValue) ? [] : [numValue]);
        }
      } else {
        rawDataPoints.push([]);
      }
    }

    // Apply preprocessing to each dimension separately
    if (rawDataPoints.length > 0 && rawDataPoints[0].length > 0) {
      const numDimensions = rawDataPoints[0].length;
      const processedData: Array<Array<number>> = [];

      for (let dim = 0; dim < numDimensions; dim++) {
        const dimensionData = rawDataPoints.map(point => point[dim] || 0);
        const processed = preprocessData(dimensionData);
        processedData.push(processed);
      }

      // Reconstruct plot data format with relative frame numbers (0-based within filtered range)
      for (let i = 0; i < rawDataPoints.length; i++) {
        const relativeFrameNumber = i; // Frame number is now simply the index in filtered data
        const processedValues = processedData.map(dimData => dimData[i]);
        plotData.push([relativeFrameNumber, ...processedValues]);
      }
    }

    return { timeSeriesData: plotData, labels: plotLabels };
  }, [data, selectedPlotColumn, preprocessMode, preprocessData]);


  const renderPlotColumnSelector = () => (
    <div className="mb-4">
      <h4 className="text-sm font-medium text-gray-900 mb-2">
        Select Column to Plot {datasetInfo?.info_meta_obj?.features &&
          `(${availableFeatureColumns.length} feature columns)`}:
      </h4>
      <div className="flex flex-wrap gap-2">
        {availableFeatureColumns.map((column, index) => (
          <button
            key={`${column.name}-${index}`} // Use name + index to ensure unique keys
            onClick={() => setSelectedPlotColumn(column.name)}
            className={`px-3 py-1 text-xs rounded-full border ${
              selectedPlotColumn === column.name
                ? 'bg-green-100 border-green-300 text-green-800'
                : 'bg-gray-100 border-gray-300 text-gray-700 hover:bg-gray-200'
            }`}
          >
            {column.name} ({column.type})
          </button>
        ))}
      </div>
      {availableFeatureColumns.length === 0 && (
        <div className="text-sm text-gray-500 italic">
          No feature columns available for plotting
        </div>
      )}
    </div>
  );

  const renderPreprocessingSelector = () => (
    <div className="mb-4">
      <h4 className="text-sm font-medium text-gray-900 mb-2">Data Preprocessing:</h4>
      <div className="flex gap-2">
        {([
          { mode: 'raw', label: 'Raw', desc: 'Original values' },
          { mode: 'diff', label: 'Diff', desc: 'First difference (changes)' },
          { mode: 'normalize', label: 'Normalize', desc: 'Scale to [0,1]' },
          { mode: 'detrend', label: 'Detrend', desc: 'Remove linear trend' }
        ] as const).map(({ mode, label, desc }) => (
          <button
            key={mode}
            onClick={() => setPreprocessMode(mode)}
            title={desc}
            className={`px-3 py-1 text-xs rounded border ${
              preprocessMode === mode
                ? 'bg-blue-100 border-blue-300 text-blue-800'
                : 'bg-gray-100 border-gray-300 text-gray-700 hover:bg-gray-200'
            }`}
          >
            {label}
          </button>
        ))}
      </div>
      <div className="text-xs text-gray-500 mt-1">
        {preprocessMode === 'raw' && 'Showing original values'}
        {preprocessMode === 'diff' && 'Showing frame-to-frame changes (great for detecting motion)'}
        {preprocessMode === 'normalize' && 'Values scaled between 0 and 1 (good for comparing different scales)'}
        {preprocessMode === 'detrend' && 'Linear trend removed (highlights deviations from trend)'}
      </div>
    </div>
  );


  const renderViewModeSelector = () => (
    <div className="mb-4">
      <div className="flex gap-2">
        {(['plot', 'table'] as const).map(mode => (
          <button
            key={mode}
            onClick={() => setViewMode(mode)}
            className={`px-3 py-1 text-sm rounded ${
              viewMode === mode
                ? 'bg-blue-600 text-white'
                : 'bg-gray-200 text-gray-700 hover:bg-gray-300'
            }`}
          >
            {mode.charAt(0).toUpperCase() + mode.slice(1)}
          </button>
        ))}
      </div>
    </div>
  );

  const renderTimePlot = () => {
    if (!selectedPlotColumn || !data.length) {
      return (
        <div className="text-center text-gray-500 py-8">
          {!selectedPlotColumn ? 'Select a column to plot' : 'No data available for plotting'}
        </div>
      );
    }

    if (timeSeriesData.length === 0) {
      return (
        <div className="text-center text-gray-500 py-8">
          No valid data points for selected column
        </div>
      );
    }

    return (
      <div className="border border-gray-300 rounded">
        <div className="bg-gray-50 px-3 py-2 border-b">
          <span className="text-sm font-medium">
            Time Series: {preprocessMode !== 'raw' ? `${preprocessMode}(${selectedPlotColumn})` : selectedPlotColumn} vs Frame Number
          </span>
          <span className="text-xs text-gray-500 ml-2">
            ({timeSeriesData.length} data points)
          </span>
        </div>
        <div className="p-4">
          <TimeSeriesPlot
            data={timeSeriesData}
            labels={labels}
            currentFrame={currentFrame}
            selectedPlotColumn={selectedPlotColumn}
          />
        </div>
      </div>
    );
  };

  const renderTable = () => {
    // Show data around current frame (now using filtered data)
    const contextStart = Math.max(0, currentFrame - 2);
    const contextEnd = Math.min(data.length, currentFrame + 3);
    const currentFrameData = data.slice(contextStart, contextEnd);

    if (!currentFrameData.length) {
      return <div className="text-center text-gray-500 py-4">No data available</div>;
    }

    const displayColumns = Object.keys(currentFrameData[0]);
    const absoluteCurrentFrame = effectiveStartFrame + currentFrame;

    return (
      <div className="overflow-auto max-h-96">
        <div className="text-xs text-gray-600 mb-2">
          Showing data around frame {currentFrame} (absolute: {absoluteCurrentFrame}) within range [{effectiveStartFrame}-{effectiveEndFrameValue}]
        </div>
        <table className="min-w-full border border-gray-300">
          <thead className="bg-gray-50">
            <tr>
              <th className="px-3 py-2 text-left text-xs font-medium text-gray-900 border-b">Abs Frame</th>
              <th className="px-3 py-2 text-left text-xs font-medium text-gray-900 border-b">Rel Frame</th>
              {displayColumns.map(column => (
                <th key={column} className="px-3 py-2 text-left text-xs font-medium text-gray-900 border-b">
                  {column}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {currentFrameData.map((row: DataRow, idx) => {
              const relativeFrameNumber = contextStart + idx; // Frame index in filtered data
              const absoluteFrameNumber = effectiveStartFrame + relativeFrameNumber; // Absolute frame in original data
              const isCurrentFrame = relativeFrameNumber === currentFrame;
              return (
                <tr key={relativeFrameNumber} className={isCurrentFrame ? 'bg-yellow-50' : (idx % 2 === 0 ? 'bg-white' : 'bg-gray-50')}>
                  <td className="px-3 py-2 text-xs font-medium text-gray-900 border-b">
                    {absoluteFrameNumber} {isCurrentFrame && '← Current'}
                  </td>
                  <td className="px-3 py-2 text-xs font-medium text-gray-500 border-b">
                    {relativeFrameNumber}
                  </td>
                  {displayColumns.map(column => (
                    <td key={column} className="px-3 py-2 text-xs text-gray-900 border-b">
                      {typeof row[column] === 'object' ? JSON.stringify(row[column]) : String(row[column] ?? '')}
                    </td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    );
  };


  if (loading) {
    return (
      <div className="p-4">
        <div className="text-center">
          <div className="text-sm text-gray-600 mb-2">Loading parquet data...</div>
          <div className="w-full bg-gray-200 rounded-full h-2">
            <div
              className="bg-blue-600 h-2 rounded-full transition-all duration-300"
              style={{ width: `${progress}%` }}
            />
          </div>
          <div className="text-xs text-gray-500 mt-1">{progress}%</div>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="p-4 bg-red-50 border border-red-200 rounded">
        <div className="text-red-800 text-sm">Error: {error}</div>
      </div>
    );
  }

  if (!metadata) {
    return (
      <div className="p-4 text-center text-gray-500">
        No parquet data available
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {/* Data Info */}
      <div className="bg-gray-50 p-3 rounded">
        <div className="grid grid-cols-2 gap-4 text-xs">
          <div>
            <span className="font-medium">Total Rows:</span> {metadata.numRows.toLocaleString()}
          </div>
          <div>
            <span className="font-medium">Columns:</span> {metadata.columns.length}
          </div>
          <div>
            <span className="font-medium">Row Groups:</span> {metadata.rowGroups}
          </div>
          <div>
            <span className="font-medium">Loaded Data:</span> {data.length} rows
          </div>
          <div>
            <span className="font-medium">Frame Range:</span> {effectiveStartFrame}-{effectiveEndFrameValue}
          </div>
          <div>
            <span className="font-medium">Effective Frames:</span> {totalFrames}
          </div>
        </div>
      </div>

      {/* Plot Column Selector */}
      {viewMode === 'plot' && renderPlotColumnSelector()}

      {/* Preprocessing Selector */}
      {viewMode === 'plot' && renderPreprocessingSelector()}

      {/* View Mode Selector */}
      {renderViewModeSelector()}

      {/* Data Visualization */}
      {viewMode === 'table' && renderTable()}
      {viewMode === 'plot' && renderTimePlot()}
    </div>
  );
}
