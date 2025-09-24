'use client';

import { useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  XMarkIcon,
  ArrowPathIcon,
  CheckCircleIcon,
  ExclamationCircleIcon,
  ClockIcon,
  ChevronDownIcon,
  ChevronRightIcon,
  ChevronDoubleLeftIcon,
  ChevronDoubleRightIcon,
  PlayIcon,
  BeakerIcon,
} from '@heroicons/react/24/outline';
import { inspectionApi, InspectionListItem, InspectionResult } from '@/api/inspectionApi';
import { useToast } from '@/contexts/ToastContext';
import FirstFrameVarianceDisplay, { type FirstFrameVarianceData } from './inspection/FirstFrameVarianceDisplay';

interface InspectionPanelProps {
  isOpen: boolean;
  onClose: () => void;
  datasetPath: string;
}

export default function InspectionPanel({ isOpen, onClose, datasetPath }: InspectionPanelProps) {
  const { showToast } = useToast();
  const [inspections, setInspections] = useState<InspectionListItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [selectedInspection, setSelectedInspection] = useState<string | null>(null);
  const [inspectionResult, setInspectionResult] = useState<InspectionResult | null>(null);
  const [pollingIntervals, setPollingIntervals] = useState<Map<string, NodeJS.Timeout>>(new Map());
  const [resultsExpanded, setResultsExpanded] = useState(true);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [autoCollapsed, setAutoCollapsed] = useState(false);

  // Load inspection list on mount
  useEffect(() => {
    if (isOpen && datasetPath) {
      loadInspections();
    }
  }, [isOpen, datasetPath]); // eslint-disable-line react-hooks/exhaustive-deps

  // Clean up polling intervals on unmount
  useEffect(() => {
    return () => {
      pollingIntervals.forEach(interval => clearInterval(interval));
    };
  }, [pollingIntervals]);

  const loadInspections = async () => {
    setLoading(true);
    try {
      const list = await inspectionApi.listInspections(datasetPath);
      setInspections(list);

      // Auto-select and collapse sidebar if there's only one inspection
      if (list.length === 1) {
        if (list[0].status === 'completed' && !selectedInspection) {
          handleViewResult(list[0].type);
        }
        // Auto-collapse sidebar when there's only one inspection
        if (!autoCollapsed) {
          setSidebarCollapsed(true);
          setAutoCollapsed(true);
        }
      }

      // Start polling for running inspections
      list.forEach(inspection => {
        if (inspection.status === 'running') {
          startPolling(inspection.type);
        }
      });
    } catch (error) {
      console.error('Failed to load inspections:', error);
      showToast('error', 'Failed to load inspections', error instanceof Error ? error.message : 'Unknown error');
    } finally {
      setLoading(false);
    }
  };

  const startPolling = (inspectionType: string) => {
    // Clear existing interval if any
    const existingInterval = pollingIntervals.get(inspectionType);
    if (existingInterval) {
      clearInterval(existingInterval);
    }

    // Set up new polling interval
    const interval = setInterval(async () => {
      try {
        const status = await inspectionApi.getInspectionStatus(datasetPath, inspectionType);

        setInspections(prev => prev.map(inspection =>
          inspection.type === inspectionType
            ? {
                ...inspection,
                status: status.status,
                progress: status.progress,
                lastComputed: status.completedAt || inspection.lastComputed
              }
            : inspection
        ));

        // Stop polling if completed or failed
        if (status.status === 'completed' || status.status === 'failed') {
          clearInterval(interval);
          setPollingIntervals(prev => {
            const newMap = new Map(prev);
            newMap.delete(inspectionType);
            return newMap;
          });

          if (status.status === 'completed') {
            showToast('success', 'Inspection Completed', `${inspectionType} analysis finished successfully`);
          } else {
            showToast('error', 'Inspection Failed', `${inspectionType} analysis failed`);
          }
        }
      } catch (error) {
        console.error('Polling error:', error);
      }
    }, 1500); // Poll every 1.5 seconds

    setPollingIntervals(prev => new Map(prev).set(inspectionType, interval));
  };

  const handleCompute = async (inspectionType: string, forceRecompute: boolean = false) => {
    try {
      const response = await inspectionApi.computeInspection(datasetPath, inspectionType, forceRecompute);

      if (response.status === 'started') {
        showToast('info', 'Inspection Started', `Starting ${inspectionType} analysis...`);
        startPolling(inspectionType);

        // Update local state
        setInspections(prev => prev.map(inspection =>
          inspection.type === inspectionType
            ? { ...inspection, status: 'running', progress: 0 }
            : inspection
        ));
      } else if (response.status === 'already_running') {
        showToast('info', 'Already Running', `${inspectionType} analysis is already in progress`);
        startPolling(inspectionType);
      } else if (response.status === 'cached') {
        showToast('info', 'Using Cached Result', `${inspectionType} has cached results available`);
      }
    } catch (error) {
      console.error('Failed to start inspection:', error);
      showToast('error', 'Failed to start inspection', error instanceof Error ? error.message : 'Unknown error');
    }
  };

  const handleViewResult = async (inspectionType: string) => {
    try {
      const result = await inspectionApi.getInspectionResult(datasetPath, inspectionType);
      setInspectionResult(result);
      setSelectedInspection(inspectionType);
    } catch (error) {
      console.error('Failed to get result:', error);
      showToast('error', 'Failed to load result', error instanceof Error ? error.message : 'Unknown error');
    }
  };


  const getStatusIcon = (status: string) => {
    switch (status) {
      case 'completed':
        return <CheckCircleIcon className="w-5 h-5 text-green-500" />;
      case 'running':
        return <ArrowPathIcon className="w-5 h-5 text-blue-500 animate-spin" />;
      case 'failed':
        return <ExclamationCircleIcon className="w-5 h-5 text-red-500" />;
      default:
        return <ClockIcon className="w-5 h-5 text-gray-400" />;
    }
  };

  return (
    <AnimatePresence>
      {isOpen && (
        <>
          {/* Backdrop with blur effect */}
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.2 }}
            className="fixed inset-0 bg-black/30 backdrop-blur-sm z-50"
            onClick={onClose}
          />

          {/* Modal */}
          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.95 }}
            transition={{ duration: 0.2 }}
            className="fixed inset-0 flex items-center justify-center z-50 pointer-events-none"
          >
            <div className="bg-white rounded-lg shadow-xl w-[90%] max-h-[85vh] m-4 flex flex-col pointer-events-auto">
              {/* Fixed Header */}
              <div className="flex items-center justify-between px-6 py-4 border-b border-gray-200 flex-shrink-0">
                <div className="flex items-center gap-3">
                  <BeakerIcon className="w-6 h-6 text-blue-600" />
                  <h2 className="text-xl font-bold text-gray-900">Dataset Inspection</h2>
                </div>
                <button
                  onClick={onClose}
                  className="p-2 hover:bg-gray-100 rounded-lg transition-colors"
                >
                  <XMarkIcon className="w-5 h-5 text-gray-500" />
                </button>
              </div>

              {/* Main Content Area */}
              <div className="flex-1 flex overflow-hidden">
                {/* Sidebar - Inspection List */}
                <motion.div
                  className={`${
                    sidebarCollapsed ? 'w-16' : 'w-80'
                  } border-r border-gray-200 bg-gray-50 flex flex-col transition-all duration-300`}
                >
                  {/* Sidebar Header */}
                  <div className="flex items-center justify-between p-3 border-b border-gray-200 bg-white">
                    {!sidebarCollapsed && (
                      <h3 className="text-sm font-semibold text-gray-700">Inspections</h3>
                    )}
                    <button
                      onClick={() => setSidebarCollapsed(!sidebarCollapsed)}
                      className="p-1.5 hover:bg-gray-100 rounded-md transition-colors"
                      title={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
                    >
                      {sidebarCollapsed ? (
                        <ChevronDoubleRightIcon className="w-4 h-4 text-gray-600" />
                      ) : (
                        <ChevronDoubleLeftIcon className="w-4 h-4 text-gray-600" />
                      )}
                    </button>
                  </div>

                  {/* Inspection List */}
                  <div className="flex-1 overflow-y-auto">

                    {loading ? (
                      <div className="flex items-center justify-center py-8">
                        <ArrowPathIcon className="w-5 h-5 animate-spin text-gray-400" />
                      </div>
                    ) : inspections.length === 0 ? (
                      <div className="flex flex-col items-center justify-center py-8 px-4">
                        <BeakerIcon className="w-8 h-8 mb-2 text-gray-400" />
                        {!sidebarCollapsed && (
                          <p className="text-xs text-gray-500 text-center">No inspections available</p>
                        )}
                      </div>
                    ) : (
                      <div className="space-y-1">
                        {inspections.map((inspection) => (
                          <div
                            key={inspection.type}
                            className={`relative group transition-all duration-200`}
                          >
                            <button
                              onClick={() => {
                                if (inspection.status === 'completed') {
                                  handleViewResult(inspection.type);
                                }
                              }}
                              className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-md transition-all ${
                                selectedInspection === inspection.type
                                  ? 'bg-blue-600 text-white shadow-md'
                                  : 'hover:bg-white hover:shadow-sm text-gray-700'
                              }`}
                              title={sidebarCollapsed ? inspection.name : undefined}
                            >
                              {/* Status Icon */}
                              <div className="flex-shrink-0">
                                {inspection.status === 'completed' ? (
                                  <CheckCircleIcon className={`w-5 h-5 ${
                                    selectedInspection === inspection.type ? 'text-white' : 'text-green-500'
                                  }`} />
                                ) : inspection.status === 'running' ? (
                                  <ArrowPathIcon className={`w-5 h-5 animate-spin ${
                                    selectedInspection === inspection.type ? 'text-white' : 'text-blue-500'
                                  }`} />
                                ) : inspection.status === 'failed' ? (
                                  <ExclamationCircleIcon className={`w-5 h-5 ${
                                    selectedInspection === inspection.type ? 'text-white' : 'text-red-500'
                                  }`} />
                                ) : (
                                  <ClockIcon className={`w-5 h-5 ${
                                    selectedInspection === inspection.type ? 'text-white/70' : 'text-gray-400'
                                  }`} />
                                )}
                              </div>

                              {/* Text Content - Hidden when collapsed */}
                              {!sidebarCollapsed && (
                                <div className="flex-1 text-left">
                                  <p className={`font-medium text-sm ${
                                    selectedInspection === inspection.type ? 'text-white' : 'text-gray-900'
                                  }`}>
                                    {inspection.name}
                                  </p>
                                  <p className={`text-xs mt-0.5 ${
                                    selectedInspection === inspection.type ? 'text-blue-100' : 'text-gray-500'
                                  }`}>
                                    {inspection.description}
                                  </p>
                                </div>
                              )}

                            </button>

                            {/* Action Buttons - Show on hover when not collapsed */}
                            {!sidebarCollapsed && inspection.status !== 'running' && (
                              <div className="absolute right-2 top-1/2 -translate-y-1/2 opacity-0 group-hover:opacity-100 transition-opacity">
                                {inspection.status === 'idle' && (
                                  <button
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      handleCompute(inspection.type);
                                    }}
                                    className="p-1 bg-blue-500 text-white rounded hover:bg-blue-600 transition-colors"
                                    title="Run inspection"
                                  >
                                    <PlayIcon className="w-3 h-3" />
                                  </button>
                                )}
                                {inspection.status === 'completed' && (
                                  <button
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      handleCompute(inspection.type, true);
                                    }}
                                    className="p-1 bg-gray-500 text-white rounded hover:bg-gray-600 transition-colors"
                                    title="Refresh"
                                  >
                                    <ArrowPathIcon className="w-3 h-3" />
                                  </button>
                                )}
                                {inspection.status === 'failed' && (
                                  <button
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      handleCompute(inspection.type, true);
                                    }}
                                    className="p-1 bg-red-500 text-white rounded hover:bg-red-600 transition-colors"
                                    title="Retry"
                                  >
                                    <ArrowPathIcon className="w-3 h-3" />
                                  </button>
                                )}
                              </div>
                            )}

                            {/* Progress bar for running inspections */}
                            {inspection.status === 'running' && inspection.progress !== undefined && !sidebarCollapsed && (
                              <div className="absolute bottom-0 left-0 right-0 h-1 bg-gray-200 rounded-b-md overflow-hidden">
                                <motion.div
                                  initial={{ width: 0 }}
                                  animate={{ width: `${inspection.progress}%` }}
                                  className="h-full bg-blue-500"
                                />
                              </div>
                            )}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </motion.div>

                {/* Main Content - Inspection Results */}
                <div className="flex-1 overflow-y-auto bg-white">
                  {!selectedInspection ? (
                    /* Empty State - No inspection selected */
                    <div className="h-full flex flex-col items-center justify-center text-gray-400">
                      <BeakerIcon className="w-16 h-16 mb-4" />
                      <p className="text-lg font-medium text-gray-600">Select an Inspection</p>
                      <p className="text-sm text-gray-500 mt-1">Choose an inspection from the sidebar to view results</p>
                    </div>
                  ) : !inspectionResult ? (
                    /* Loading State */
                    <div className="h-full flex flex-col items-center justify-center">
                      <ArrowPathIcon className="w-8 h-8 animate-spin text-gray-400 mb-3" />
                      <p className="text-gray-600">Loading inspection results...</p>
                    </div>
                  ) : (
                    /* Inspection Results Display */
                    <div className="h-full">
                      <div className="p-6 space-y-6">
                        {/* Results Header */}
                        <div className="flex items-center justify-between pb-4 border-b">
                          <div>
                            <h3 className="text-2xl font-bold text-gray-900">
                              {inspections.find(i => i.type === selectedInspection)?.name}
                            </h3>
                            <p className="text-sm text-gray-600 mt-1">
                              {inspections.find(i => i.type === selectedInspection)?.description}
                            </p>
                          </div>
                          <div className="flex items-center gap-2">
                            <button
                              onClick={() => handleCompute(selectedInspection!, true)}
                              className="px-3 py-1.5 bg-gray-100 text-gray-700 rounded-md hover:bg-gray-200 text-sm font-medium transition-colors"
                            >
                              <ArrowPathIcon className="w-4 h-4 inline mr-1" />
                              Refresh
                            </button>
                          </div>
                        </div>

                        <div className="space-y-4">
                          {/* Inspection Name */}
                          <div>
                            <label className="block text-xs font-medium text-gray-500 uppercase tracking-wider mb-1">
                              Inspection Type
                            </label>
                            <p className="text-sm font-medium text-gray-900">
                              {inspections.find(i => i.type === selectedInspection)?.name}
                            </p>
                          </div>

                          {/* Metadata */}
                          <div>
                            <label className="block text-xs font-medium text-gray-500 uppercase tracking-wider mb-1">
                              Computation Details
                            </label>
                            <div className="bg-gray-50 rounded-md p-3">
                              <dl className="space-y-2">
                                <div className="flex justify-between">
                                  <dt className="text-sm font-medium text-gray-600">Computed At:</dt>
                                  <dd className="text-sm text-gray-900">
                                    {new Date(inspectionResult.metadata.computedAt).toLocaleString()}
                                  </dd>
                                </div>
                                <div className="flex justify-between">
                                  <dt className="text-sm font-medium text-gray-600">Episodes Processed:</dt>
                                  <dd className="text-sm text-gray-900">{inspectionResult.metadata.episodesProcessed}</dd>
                                </div>
                                <div className="flex justify-between">
                                  <dt className="text-sm font-medium text-gray-600">Computation Time:</dt>
                                  <dd className="text-sm text-gray-900">{inspectionResult.metadata.computationTime.toFixed(1)}s</dd>
                                </div>
                              </dl>
                            </div>
                          </div>

                          {/* Results Data - Custom display for specific inspection types */}
                          {selectedInspection === 'first_frame_variance' && inspectionResult.data && 'views' in inspectionResult.data ? (
                            <div>
                              <label className="block text-xs font-medium text-gray-500 uppercase tracking-wider mb-3">
                                Visualization Results
                              </label>
                              <FirstFrameVarianceDisplay data={inspectionResult.data as unknown as FirstFrameVarianceData} />
                            </div>
                          ) : (
                            /* Generic Results Data - Collapsible */
                            <div>
                              <button
                                onClick={() => setResultsExpanded(!resultsExpanded)}
                                className="flex items-center justify-between w-full text-left mb-2"
                              >
                                <label className="text-xs font-medium text-gray-500 uppercase tracking-wider">
                                  Result Data
                                </label>
                                <div className="p-1 rounded hover:bg-gray-100 transition-colors">
                                  {resultsExpanded ? (
                                    <ChevronDownIcon className="w-4 h-4 text-gray-600" />
                                  ) : (
                                    <ChevronRightIcon className="w-4 h-4 text-gray-600" />
                                  )}
                                </div>
                              </button>

                              <AnimatePresence>
                                {resultsExpanded && (
                                  <motion.div
                                    initial={{ height: 0, opacity: 0 }}
                                    animate={{ height: 'auto', opacity: 1 }}
                                    exit={{ height: 0, opacity: 0 }}
                                    transition={{ duration: 0.2 }}
                                    className="overflow-hidden"
                                  >
                                    <div className="bg-gray-900 rounded-lg p-4">
                                      <pre className="text-xs font-mono text-green-400 whitespace-pre-wrap overflow-auto" style={{ maxHeight: '60vh' }}>
                                        {JSON.stringify(inspectionResult.data, null, 2)}
                                      </pre>
                                    </div>
                                  </motion.div>
                                )}
                              </AnimatePresence>
                            </div>
                          )}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </div>
          </motion.div>
        </>
      )}
    </AnimatePresence>
  );
}
