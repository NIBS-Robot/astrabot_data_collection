'use client';

import { useMemo, memo } from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer
} from 'recharts';

interface TimeSeriesPlotProps {
  data: Array<Array<number | null>>;
  labels: string[];
  selectedPlotColumns: string[];
}

interface ChartDataPoint {
  frame: number;
  [key: string]: number | null;
}

function TimeSeriesPlot({
  data,
  labels,
  selectedPlotColumns
}: TimeSeriesPlotProps) {
  // Convert dygraph-style data to Recharts format
  const chartData = useMemo(() => {
    if (!data.length || !labels.length) return [];

    const result: ChartDataPoint[] = [];

    for (const row of data) {
      const dataPoint: ChartDataPoint = {
        frame: row[0] as number || 0
      };

      // Add all series values (skip frame column at index 0)
      for (let i = 1; i < labels.length; i++) {
        const seriesName = labels[i];
        dataPoint[seriesName] = row[i];
      }

      result.push(dataPoint);
    }

    return result;
  }, [data, labels]);

  // Generate colors for different series
  const colors = [
    '#8884d8', '#82ca9d', '#ffc658', '#ff7c7c', '#8dd1e1',
    '#d084d0', '#87d068', '#ffb347', '#ff6b6b', '#4ecdc4'
  ];

  if (!chartData.length || labels.length < 2) {
    return (
      <div className="text-center text-gray-500 py-8">
        No data available for plotting
      </div>
    );
  }

  const dataSeriesLabels = labels.slice(1); // Remove 'Frame' label

  return (
    <div className="w-full h-80">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={chartData} margin={{ top: 20, right: 30, left: 20, bottom: 60 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
          <XAxis
            dataKey="frame"
            type="number"
            scale="linear"
            domain={['dataMin', 'dataMax']}
            label={{ value: 'Frame Number', position: 'insideBottom', offset: -5 }}
            tick={{ fontSize: 12 }}
          />
          <YAxis
            label={{ value: selectedPlotColumns.length === 1 ? selectedPlotColumns[0] : 'Value', angle: -90, position: 'insideLeft' }}
            tick={{ fontSize: 12 }}
          />
          <Tooltip
            formatter={(value, name) => {
              if (typeof value === 'number') {
                return [value.toFixed(4), name];
              }
              return [value, name];
            }}
            labelFormatter={(label) => `Frame: ${label}`}
            contentStyle={{
              backgroundColor: '#fff',
              border: '1px solid #ccc',
              borderRadius: '4px',
              fontSize: '12px'
            }}
          />
          <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '10px' }} />

          {/* Plot all data series */}
          {dataSeriesLabels.map((seriesName, index) => (
            <Line
              key={seriesName}
              type="monotone"
              dataKey={seriesName}
              stroke={colors[index % colors.length]}
              strokeWidth={2}
              dot={false}
              connectNulls={false}
              name={seriesName}
              activeDot={{ r: 4, fill: colors[index % colors.length] }}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

// Memoize the component to prevent re-renders when parent re-renders
// Use a custom comparison function to only re-render when data, labels, or selectedPlotColumns change
const MemoizedTimeSeriesPlot = memo(TimeSeriesPlot, (prevProps, nextProps) => {
  return (
    prevProps.data === nextProps.data &&
    prevProps.labels === nextProps.labels &&
    JSON.stringify(prevProps.selectedPlotColumns) === JSON.stringify(nextProps.selectedPlotColumns)
  );
});

MemoizedTimeSeriesPlot.displayName = 'TimeSeriesPlot';

export default MemoizedTimeSeriesPlot;
