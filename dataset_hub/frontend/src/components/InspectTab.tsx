import React, { useState, useEffect, useCallback } from 'react';
import {
  PlayIcon,
  ArrowPathIcon,
  TrashIcon,
  ArrowDownTrayIcon,
  ExclamationTriangleIcon,
} from '@heroicons/react/24/outline';
import RerunViewer from './RerunViewer';
import { inspectApi, ComputationStatus } from '../api/inspectApi';

interface InspectTabProps {
  datasetPath: string;
}

const InspectTab: React.FC<InspectTabProps> = ({ datasetPath }) => {
  const [inspectionType, setInspectionType] = useState('eef');
  const [computationStatus, setComputationStatus] = useState<ComputationStatus | null>(null);
  const [isComputing, setIsComputing] = useState(false);
  const [resultPath, setResultPath] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lastComputedAt, setLastComputedAt] = useState<string | null>(null);
  const [isStale, setIsStale] = useState(false);

  // Parameters
  const [episodeRange, setEpisodeRange] = useState('0-5');
  const [samplingRate, setSamplingRate] = useState(5);

  // Check for existing result on mount and when inspection type changes
  useEffect(() => {
    checkExistingResult();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasetPath, inspectionType]);

  const checkExistingResult = async () => {
    try {
      const result = await inspectApi.getInspectionResult(datasetPath, inspectionType);

      if (result.status === 'available' && result.result) {
        setResultPath(result.result.result_path);
        setLastComputedAt(result.result.computed_at);
        setIsStale(result.result.stale);
        setError(null);
      } else if (result.status === 'computing' && result.computation_id) {
        // Resume polling if computation is in progress
        setIsComputing(true);
        pollComputationStatus(result.computation_id);
      } else {
        setResultPath(null);
        setLastComputedAt(null);
      }
    } catch (err) {
      console.error('Error checking existing result:', err);
    }
  };

  const parseEpisodeRange = (range: string): number[] => {
    const parts = range.split('-').map(p => parseInt(p.trim()));
    if (parts.length === 2 && !isNaN(parts[0]) && !isNaN(parts[1])) {
      const [start, end] = parts;
      return Array.from({ length: end - start + 1 }, (_, i) => start + i);
    }
    // Try parsing as comma-separated list
    const episodes = range.split(',').map(p => parseInt(p.trim())).filter(n => !isNaN(n));
    return episodes.length > 0 ? episodes : [0, 1, 2]; // Default
  };

  const startComputation = async (forceRefresh = false) => {
    try {
      setError(null);
      setIsComputing(true);

      const episodes = parseEpisodeRange(episodeRange);

      const response = await inspectApi.computeInspection({
        dataset_path: datasetPath,
        inspection_type: inspectionType,
        force_refresh: forceRefresh,
        parameters: {
          episodes,
          sampling_rate: samplingRate,
        },
      });

      if (response.status === 'cached' && response.cached_result) {
        // Use cached result
        setResultPath(response.cached_result.result_path);
        setLastComputedAt(response.cached_result.computed_at);
        setIsStale(response.cached_result.stale);
        setIsComputing(false);
      } else if (response.computation_id) {
        // Poll for status
        pollComputationStatus(response.computation_id);
      }
    } catch (err) {
      console.error('Error starting computation:', err);
      setError(err instanceof Error ? err.message : 'Failed to start computation');
      setIsComputing(false);
    }
  };

  const pollComputationStatus = useCallback(async (computationId: string) => {
    const pollInterval = setInterval(async () => {
      try {
        const status = await inspectApi.getComputationStatus(computationId);
        setComputationStatus(status);

        if (status.status === 'completed') {
          clearInterval(pollInterval);
          setIsComputing(false);
          setResultPath(status.result_path || null);
          setLastComputedAt(new Date().toISOString());
          setError(null);
        } else if (status.status === 'failed') {
          clearInterval(pollInterval);
          setIsComputing(false);
          setError(status.error || 'Computation failed');
        }
      } catch (err) {
        console.error('Error polling status:', err);
        clearInterval(pollInterval);
        setIsComputing(false);
        setError('Failed to get computation status');
      }
    }, 1000); // Poll every second

    // Clean up on unmount
    return () => clearInterval(pollInterval);
  }, []);

  const handleDelete = async () => {
    try {
      await inspectApi.deleteCache(datasetPath, inspectionType);
      setResultPath(null);
      setLastComputedAt(null);
      setError(null);
    } catch (err) {
      console.error('Error deleting cache:', err);
      setError('Failed to delete cache');
    }
  };

  const handleDownload = () => {
    if (resultPath) {
      window.open(inspectApi.getDownloadUrl(resultPath), '_blank');
    }
  };

  const getRrdUrl = () => {
    return resultPath ? inspectApi.getRrdUrl(resultPath) : null;
  };

  return (
    <div className="w-full p-6">
      {/* Controls */}
      <div className="space-y-4 mb-6">
        <div className="flex flex-wrap gap-4 items-center">
          {/* Inspection Type Selector */}
          <div className="flex-1 min-w-[200px]">
            <label className="block text-sm font-medium text-gray-700 mb-1">
              Inspection Type
            </label>
            <select
              value={inspectionType}
              onChange={(e) => setInspectionType(e.target.value)}
              disabled={isComputing}
              className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:bg-gray-100"
            >
              <option value="eef">EEF Trajectory</option>
              <option value="joint_angles" disabled>Joint Angles (Coming Soon)</option>
              <option value="gripper_states" disabled>Gripper States (Coming Soon)</option>
            </select>
          </div>

          {/* Episodes Input */}
          <div className="min-w-[200px]">
            <label className="block text-sm font-medium text-gray-700 mb-1">
              Episodes (e.g., 0-5 or 0,1,2)
            </label>
            <input
              type="text"
              value={episodeRange}
              onChange={(e) => setEpisodeRange(e.target.value)}
              disabled={isComputing}
              className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:bg-gray-100"
            />
          </div>

          {/* Sampling Rate Input */}
          <div className="min-w-[120px]">
            <label className="block text-sm font-medium text-gray-700 mb-1">
              Sampling Rate
            </label>
            <input
              type="number"
              value={samplingRate}
              onChange={(e) => setSamplingRate(parseInt(e.target.value) || 1)}
              disabled={isComputing}
              min="1"
              max="100"
              className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:bg-gray-100"
            />
          </div>

          {/* Action Buttons */}
          <div className="flex gap-2 mt-6">
            {!resultPath ? (
              <button
                onClick={() => startComputation(false)}
                disabled={isComputing}
                className="flex items-center gap-2 px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:bg-gray-400 transition-colors"
              >
                <PlayIcon className="w-4 h-4" />
                Generate
              </button>
            ) : (
              <>
                <button
                  onClick={() => startComputation(true)}
                  disabled={isComputing}
                  className="p-2 text-blue-600 hover:bg-blue-50 rounded-lg transition-colors disabled:text-gray-400"
                  title="Regenerate visualization"
                >
                  <ArrowPathIcon className="w-5 h-5" />
                </button>
                <button
                  onClick={handleDownload}
                  disabled={isComputing}
                  className="p-2 text-gray-600 hover:bg-gray-50 rounded-lg transition-colors disabled:text-gray-400"
                  title="Download .rrd file"
                >
                  <ArrowDownTrayIcon className="w-5 h-5" />
                </button>
                <button
                  onClick={handleDelete}
                  disabled={isComputing}
                  className="p-2 text-red-600 hover:bg-red-50 rounded-lg transition-colors disabled:text-gray-400"
                  title="Delete cached result"
                >
                  <TrashIcon className="w-5 h-5" />
                </button>
              </>
            )}
          </div>

          {/* Status Badge */}
          {lastComputedAt && (
            <div className={`px-3 py-1 rounded-full text-xs font-medium ${
              isStale ? 'bg-yellow-100 text-yellow-800' : 'bg-green-100 text-green-800'
            }`}>
              Computed: {new Date(lastComputedAt).toLocaleString()}
            </div>
          )}
        </div>

        {/* Progress indicator */}
        {isComputing && computationStatus && (
          <div className="space-y-2">
            <div className="flex items-center gap-3">
              <div className="animate-spin rounded-full h-4 w-4 border-b-2 border-blue-600"></div>
              <span className="text-sm text-gray-600">
                {computationStatus.message || 'Processing...'}
              </span>
              <span className="text-sm text-gray-500">
                {Math.round(computationStatus.progress * 100)}%
              </span>
            </div>
            <div className="w-full bg-gray-200 rounded-full h-2">
              <div
                className="bg-blue-600 h-2 rounded-full transition-all duration-300"
                style={{ width: `${computationStatus.progress * 100}%` }}
              />
            </div>
          </div>
        )}

        {/* Error display */}
        {error && (
          <div className="flex items-start gap-3 p-4 bg-red-50 border border-red-200 rounded-lg">
            <ExclamationTriangleIcon className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
            <div className="flex-1">
              <p className="text-red-700">{error}</p>
            </div>
            <button
              onClick={() => setError(null)}
              className="text-red-600 hover:text-red-800"
            >
              ×
            </button>
          </div>
        )}

        {/* Stale warning */}
        {isStale && (
          <div className="flex items-start gap-3 p-4 bg-yellow-50 border border-yellow-200 rounded-lg">
            <ExclamationTriangleIcon className="w-5 h-5 text-yellow-600 flex-shrink-0 mt-0.5" />
            <p className="text-yellow-700 text-sm">
              This visualization may be outdated. The dataset has been modified since it was generated.
              Click the refresh button to regenerate.
            </p>
          </div>
        )}
      </div>

      {/* Rerun Viewer */}
      {resultPath && !isComputing && (
        <div className="mt-6">
          <h4 className="text-sm font-medium text-gray-700 mb-3">Visualization</h4>
          <RerunViewer rrdUrl={getRrdUrl()} height="600px" />
        </div>
      )}

      {/* Empty state */}
      {!resultPath && !isComputing && !error && (
        <div className="h-96 flex items-center justify-center bg-gray-50 border-2 border-dashed border-gray-300 rounded-lg">
          <div className="text-center space-y-3">
            <div className="text-gray-400">
              <svg className="mx-auto h-12 w-12" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" />
              </svg>
            </div>
            <h3 className="text-lg font-medium text-gray-900">No visualization available</h3>
            <p className="text-sm text-gray-500">
              Click &quot;Generate&quot; to create a visualization of the dataset
            </p>
          </div>
        </div>
      )}
    </div>
  );
};

export default InspectTab;
