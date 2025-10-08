'use client';

import { Fragment, useState, useEffect } from 'react';
import { Dialog, Transition } from '@headlessui/react';
import { ArrowTopRightOnSquareIcon, XMarkIcon } from '@heroicons/react/24/outline';

interface ParquetTableViewerProps {
  path: string;
  getStreamUrl: (path: string) => string;
}

export default function ParquetTableViewer({ path, getStreamUrl }: ParquetTableViewerProps) {
  const [currentPage, setCurrentPage] = useState(0);
  const [totalRows, setTotalRows] = useState(0);
  const [columns, setColumns] = useState<string[]>([]);
  const [data, setData] = useState<Record<string, unknown>[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [enlargedImage, setEnlargedImage] = useState<string | null>(null);

  const rowsPerPage = 50;
  const totalPages = Math.ceil(totalRows / rowsPerPage);

  // Helper function to detect if a string is base64 encoded image data
  const isBase64Image = (value: unknown): boolean => {
    if (typeof value !== 'string') return false;
    // Check for common base64 image patterns
    return /^data:image\/[a-zA-Z]+;base64,/.test(value) ||
           (value.length > 100 && /^[A-Za-z0-9+/]+={0,2}$/.test(value.slice(0, 100)));
  };

  // Helper function to format cell value with truncation
  const formatCellValue = (value: unknown, maxLength = 100): string => {
    if (value === null || value === undefined) return '';

    // Convert to string
    const str = typeof value === 'object' ? JSON.stringify(value) : String(value);

    // Truncate if too long
    if (str.length > maxLength) {
      return str.slice(0, maxLength) + '...';
    }

    return str;
  };

  // Helper function to render cell content (including images)
  const renderCellContent = (value: unknown): React.ReactNode => {
    if (value === null || value === undefined) return '';

    // Check for base64 image and render it
    if (isBase64Image(value)) {
      const imgSrc = typeof value === 'string' && value.startsWith('data:image/')
        ? value
        : `data:image/png;base64,${value}`;

      return (
        <img
          src={imgSrc}
          alt="cell content"
          className="max-w-[200px] max-h-[100px] object-contain cursor-pointer hover:opacity-80 transition-opacity"
          onClick={() => setEnlargedImage(imgSrc)}
        />
      );
    }

    // Otherwise, return formatted text
    return formatCellValue(value);
  };

  useEffect(() => {
    let cancelled = false;

    async function loadParquetPage() {
      setLoading(true);
      setError(null);

      try {
        const url = getStreamUrl(path);

        // Dynamically import hyparquet functions
        const { asyncBufferFromUrl, parquetMetadataAsync, parquetReadObjects } = await import('hyparquet');

        // Create async buffer for partial loading
        const file = await asyncBufferFromUrl({ url });

        // Load metadata to get total rows
        const metadata = await parquetMetadataAsync(file);
        const numRows = Number(metadata.num_rows || 0);

        if (!cancelled) {
          setTotalRows(numRows);

          // Calculate row range for current page
          const rowStart = currentPage * rowsPerPage;
          const rowEnd = Math.min(rowStart + rowsPerPage, numRows);

          // Load only the rows for current page
          const pageData = await parquetReadObjects({
            file,
            rowStart,
            rowEnd,
            rowFormat: 'object'
          });

          if (!cancelled) {
            setData(Array.isArray(pageData) ? pageData : []);

            // Extract column names
            if (pageData.length > 0) {
              const keys = new Set<string>();
              pageData.forEach(row => Object.keys(row).forEach(k => keys.add(k)));
              setColumns(Array.from(keys));
            }
          }
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load parquet file');
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    loadParquetPage();

    return () => {
      cancelled = true;
    };
  }, [path, currentPage, getStreamUrl]);

  const handlePrevPage = () => {
    if (currentPage > 0) {
      setCurrentPage(currentPage - 1);
    }
  };

  const handleNextPage = () => {
    if (currentPage < totalPages - 1) {
      setCurrentPage(currentPage + 1);
    }
  };

  const handleJumpToPage = (pageNum: number) => {
    if (pageNum >= 0 && pageNum < totalPages) {
      setCurrentPage(pageNum);
    }
  };

  return (
    <div className="flex flex-col h-[70vh]">
      <div className="flex items-center justify-between border-b px-3 py-2 bg-gray-50 text-xs text-gray-600">
        <div className="flex items-center gap-3">
          <span>Total Rows: {totalRows.toLocaleString()}</span>
          <span>Page {currentPage + 1} of {totalPages}</span>
          <span>Showing rows {currentPage * rowsPerPage + 1}-{Math.min((currentPage + 1) * rowsPerPage, totalRows)}</span>
        </div>
        <div className="flex items-center gap-3">
          <a className="inline-flex items-center gap-1 text-blue-600 hover:text-blue-800"
             href={getStreamUrl(path)} target="_blank" rel="noreferrer">
            <ArrowTopRightOnSquareIcon className="w-4 h-4" /> Open
          </a>
        </div>
      </div>

      <div className="flex-1 overflow-auto">
        {loading ? (
          <div className="p-4 text-gray-500">Loading parquet data...</div>
        ) : error ? (
          <div className="p-4 text-red-600">Error: {error}</div>
        ) : data && data.length > 0 ? (
          <div className="overflow-auto">
            <table className="min-w-full text-xs">
              <thead className="sticky top-0 bg-gray-100">
                <tr>
                  <th className="px-2 py-1 text-left font-semibold text-gray-700 border-b">#</th>
                  {columns.map(col => (
                    <th key={col} className="px-2 py-1 text-left font-semibold text-gray-700 border-b">{col}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {data.map((row: Record<string, unknown>, idx) => (
                  <tr key={idx} className={idx % 2 === 0 ? 'bg-white' : 'bg-gray-50'}>
                    <td className="px-2 py-1 border-b text-gray-500">
                      {currentPage * rowsPerPage + idx + 1}
                    </td>
                    {columns.map(col => (
                      <td key={col} className="px-2 py-1 border-b align-top max-w-xs">
                        {renderCellContent(row[col])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="p-4 text-gray-500">No data</div>
        )}
      </div>

      {/* Pagination Controls */}
      {!loading && !error && totalPages > 1 && (
        <div className="flex items-center justify-between border-t px-3 py-2 bg-gray-50">
          <button
            onClick={handlePrevPage}
            disabled={currentPage === 0}
            className={`px-3 py-1 text-xs rounded border ${
              currentPage === 0
                ? 'bg-gray-100 text-gray-400 cursor-not-allowed'
                : 'bg-white text-gray-700 hover:bg-gray-100'
            }`}
          >
            Previous
          </button>

          <div className="flex items-center gap-2">
            <span className="text-xs text-gray-600">
              Page {currentPage + 1} of {totalPages}
            </span>
            <span className="text-xs text-gray-400">|</span>
            <label className="flex items-center gap-2 text-xs text-gray-600">
              Go to:
              <input
                type="number"
                min="1"
                max={totalPages}
                placeholder={(currentPage + 1).toString()}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    const pageNum = parseInt((e.target as HTMLInputElement).value) - 1;
                    handleJumpToPage(pageNum);
                    (e.target as HTMLInputElement).value = '';
                  }
                }}
                className="w-16 px-2 py-1 border rounded text-xs"
              />
            </label>
          </div>

          <button
            onClick={handleNextPage}
            disabled={currentPage >= totalPages - 1}
            className={`px-3 py-1 text-xs rounded border ${
              currentPage >= totalPages - 1
                ? 'bg-gray-100 text-gray-400 cursor-not-allowed'
                : 'bg-white text-gray-700 hover:bg-gray-100'
            }`}
          >
            Next
          </button>
        </div>
      )}

      {/* Image Enlargement Modal */}
      <Transition appear show={!!enlargedImage} as={Fragment}>
        <Dialog as="div" className="relative z-50" onClose={() => setEnlargedImage(null)}>
          <Transition.Child
            as={Fragment}
            enter="ease-out duration-300"
            enterFrom="opacity-0"
            enterTo="opacity-100"
            leave="ease-in duration-200"
            leaveFrom="opacity-100"
            leaveTo="opacity-0"
          >
            <div className="fixed inset-0 bg-black/50 backdrop-blur-sm" />
          </Transition.Child>

          <div className="fixed inset-0 overflow-y-auto">
            <div className="flex min-h-full items-center justify-center p-4">
              <Transition.Child
                as={Fragment}
                enter="ease-out duration-300"
                enterFrom="opacity-0 scale-95"
                enterTo="opacity-100 scale-100"
                leave="ease-in duration-200"
                leaveFrom="opacity-100 scale-100"
                leaveTo="opacity-0 scale-95"
              >
                <Dialog.Panel className="relative max-w-[90vw] max-h-[90vh] transform overflow-hidden rounded-lg bg-white shadow-2xl transition-all">
                  <button
                    onClick={() => setEnlargedImage(null)}
                    className="absolute top-2 right-2 z-10 p-2 bg-white rounded-full hover:bg-gray-100 shadow-lg"
                  >
                    <XMarkIcon className="w-6 h-6 text-gray-700" />
                  </button>
                  {enlargedImage && (
                    <img
                      src={enlargedImage}
                      alt="Enlarged view"
                      className="max-w-[90vw] max-h-[90vh] object-contain"
                    />
                  )}
                </Dialog.Panel>
              </Transition.Child>
            </div>
          </div>
        </Dialog>
      </Transition>
    </div>
  );
}
