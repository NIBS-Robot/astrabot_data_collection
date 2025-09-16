'use client';

import { useState, useEffect } from 'react';
import { useRouter } from 'next/navigation';
import { FileObject, DirectoryListingResponse, BranchInfo } from '@/types/api';
import { apiClient } from '@/lib/api';
import BranchCreateDialog from './BranchCreateDialog';
import { useToast } from '@/contexts/ToastContext';
import {
  FolderIcon,
  DocumentIcon,
  ChevronLeftIcon,
  ChevronRightIcon,
  HomeIcon,
  ArrowPathIcon,
  Square2StackIcon
} from '@heroicons/react/24/outline';
import DatasetIcon from '@/components/icons/DatasetIcon';

interface FileBrowserProps {
  initialPath?: string;
}

export default function FileBrowser({ initialPath = '' }: FileBrowserProps) {
  const router = useRouter();
  const { showToast } = useToast();
  const [currentPath, setCurrentPath] = useState(initialPath);
  const [files, setFiles] = useState<FileObject[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<string[]>([initialPath]);
  const [historyIndex, setHistoryIndex] = useState(0);
  const [showBranchDialog, setShowBranchDialog] = useState(false);
  const [selectedBranchForFork, setSelectedBranchForFork] = useState<string>('main');
  const [hoveredBranch, setHoveredBranch] = useState<string | null>(null);

  const fetchDirectory = async (path: string) => {
    setLoading(true);
    setError(null);
    try {
      const response: DirectoryListingResponse = await apiClient.listDirectory(path);
      setFiles(response.objects);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load directory');
      setFiles([]);
    } finally {
      setLoading(false);
    }
  };

  const navigateTo = (path: string) => {
    setCurrentPath(path);

    // Update history
    const newHistory = history.slice(0, historyIndex + 1);
    newHistory.push(path);
    setHistory(newHistory);
    setHistoryIndex(newHistory.length - 1);
  };

  const goBack = () => {
    if (historyIndex > 0) {
      const newIndex = historyIndex - 1;
      setHistoryIndex(newIndex);
      setCurrentPath(history[newIndex]);
    }
  };

  const goForward = () => {
    if (historyIndex < history.length - 1) {
      const newIndex = historyIndex + 1;
      setHistoryIndex(newIndex);
      setCurrentPath(history[newIndex]);
    }
  };

  const goHome = () => {
    navigateTo('');
  };

  const refresh = () => {
    fetchDirectory(currentPath);
  };

  const formatFileSize = (bytes: number): string => {
    const sizes = ['B', 'KB', 'MB', 'GB'];
    if (bytes === 0) return '0 B';
    const i = Math.floor(Math.log(bytes) / Math.log(1024));
    return `${Math.round(bytes / Math.pow(1024, i) * 100) / 100} ${sizes[i]}`;
  };

  const formatDate = (dateString: string): string => {
    return new Date(dateString).toLocaleDateString();
  };

  const handleFileClick = (file: FileObject) => {
    if (file.is_directory && !file.is_dataset) {
      navigateTo(file.path);
    } else if (file.is_dataset) {
      // Navigate to dataset detail page
      router.push(`/dataset/${file.path}`);
    } else {
      // For files, open in new tab
      const url = apiClient.getFileStreamUrl(file.path);
      window.open(url, '_blank');
    }
  };

  const handleForkBranch = (branchName: string, e: React.MouseEvent) => {
    e.stopPropagation(); // Prevent triggering the file click
    setSelectedBranchForFork(branchName);
    setShowBranchDialog(true);
  };

  const handleBranchCreated = (branch: BranchInfo) => {
    // Show success toast
    showToast('success', 'Branch Created', `Successfully created branch "${branch.id}"`);

    // Navigate to root to see the new branch
    if (currentPath !== '') {
      navigateTo('');
    } else {
      // Already at root, just refresh
      fetchDirectory('');
    }
  };

  useEffect(() => {
    fetchDirectory(currentPath);
  }, [currentPath]);

  return (
    <div className="w-full h-full flex flex-col bg-white border border-gray-200 rounded-lg overflow-hidden">
      {/* Toolbar */}
      <div className="flex items-center gap-2 p-4 bg-gray-50 border-b border-gray-200">
        <button
          onClick={goBack}
          disabled={historyIndex <= 0}
          className="p-2 rounded-md hover:bg-gray-200 disabled:opacity-50 disabled:hover:bg-gray-50"
        >
          <ChevronLeftIcon className="w-5 h-5" />
        </button>
        <button
          onClick={goForward}
          disabled={historyIndex >= history.length - 1}
          className="p-2 rounded-md hover:bg-gray-200 disabled:opacity-50 disabled:hover:bg-gray-50"
        >
          <ChevronRightIcon className="w-5 h-5" />
        </button>
        <button
          onClick={goHome}
          className="p-2 rounded-md hover:bg-gray-200"
        >
          <HomeIcon className="w-5 h-5" />
        </button>
        <button
          onClick={refresh}
          className="p-2 rounded-md hover:bg-gray-200"
        >
          <ArrowPathIcon className={`w-5 h-5 ${loading ? 'animate-spin' : ''}`} />
        </button>

        {/* Path breadcrumb */}
        <div className="flex-1 ml-4">
          <div className="text-sm text-gray-600">
            /{currentPath}
          </div>
        </div>
      </div>

      {/* File list */}
      <div className="flex-1 overflow-auto">
        {error ? (
          <div className="p-4 text-red-600 bg-red-50 border-b border-red-200">
            Error: {error}
          </div>
        ) : null}

        {loading ? (
          <div className="p-4 text-gray-500">
            Loading...
          </div>
        ) : (
          <div className="divide-y divide-gray-200">
            {files.map((file) => (
              <div
                key={file.path}
                onClick={() => handleFileClick(file)}
                className={`flex items-center gap-3 p-3 hover:bg-gray-50 ${
                  file.is_dataset ? 'cursor-pointer' :
                  file.is_directory ? 'cursor-pointer' :
                  'cursor-pointer'
                }`}
              >
                <div className="flex-shrink-0">
                  {file.is_dataset ? (
                    <DatasetIcon size={20} />
                  ) : file.is_directory ? (
                    <FolderIcon className="w-5 h-5 text-blue-500" />
                  ) : (
                    <DocumentIcon className="w-5 h-5 text-gray-400" />
                  )}
                </div>
                <div className="flex-1 min-w-0">
                  <div className={`text-sm font-medium truncate ${
                    file.is_dataset ? 'text-blue-700' : 'text-gray-900'
                  }`}>
                    {file.name}
                    {file.is_dataset && (
                      <span className="ml-2 inline-flex items-center px-2 py-0.5 rounded text-xs font-medium bg-blue-100 text-blue-800">
                        Dataset
                      </span>
                    )}
                    {currentPath === '' && file.is_directory && !file.is_dataset && (
                      <button
                        onClick={(e) => handleForkBranch(file.name, e)}
                        onMouseEnter={() => setHoveredBranch(file.name)}
                        onMouseLeave={() => setHoveredBranch(null)}
                        className="ml-2 inline-flex items-center gap-1 px-2 py-0.5 rounded text-xs font-medium bg-blue-100 text-blue-800 hover:bg-blue-600 hover:text-white transition-all duration-200 group"
                        title="Click to fork this branch"
                      >
                        {hoveredBranch === file.name ? (
                          <>
                            <Square2StackIcon className="w-3 h-3 animate-pulse" />
                            <span>Fork</span>
                          </>
                        ) : (
                          <>
                            <Square2StackIcon className="w-3 h-3 opacity-60" />
                            <span>Branch</span>
                          </>
                        )}
                      </button>
                    )}
                  </div>
                </div>
                <div className="flex-shrink-0 text-xs text-gray-500">
                  {file.is_file ? formatFileSize(file.size) : '—'}
                </div>
                <div className="flex-shrink-0 text-xs text-gray-500 w-20">
                  {formatDate(file.modified_at)}
                </div>
              </div>
            ))}

            {files.length === 0 && !loading && (
              <div className="p-8 text-center text-gray-500">
                This directory is empty
              </div>
            )}
          </div>
        )}
      </div>

      {/* Branch Create Dialog */}
      <BranchCreateDialog
        isOpen={showBranchDialog}
        onClose={() => setShowBranchDialog(false)}
        sourceBranch={selectedBranchForFork}
        onBranchCreated={handleBranchCreated}
      />
    </div>
  );
}
