import { useState, useEffect, useCallback } from 'react';
import { parquetReadObjects, parquetMetadataAsync } from 'hyparquet';

export interface ParquetColumn {
  name: string;
  type: string;
  path: string[];
}

export interface ParquetMetadata {
  columns: ParquetColumn[];
  numRows: number;
  rowGroups: number;
  version: string;
}

export interface ParquetData {
  data: Record<string, unknown>[];
  metadata: ParquetMetadata | null;
  loading: boolean;
  error: string | null;
  progress: number;
}

interface UseParquetDataOptions {
  url?: string;
  columns?: string[];
  maxRows?: number;
  chunkSize?: number;
}

export function useParquetData(options: UseParquetDataOptions = {}): ParquetData & {
  loadData: () => Promise<void>;
} {
  const [data, setData] = useState<Record<string, unknown>[]>([]);
  const [metadata, setMetadata] = useState<ParquetMetadata | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [progress, setProgress] = useState(0);

  const loadData = useCallback(async () => {
    if (!options.url) return;

    setLoading(true);
    setError(null);
    setProgress(0);

    try {
      // Load file buffer with custom fetch to avoid HEAD request issues
      setProgress(10);

      // First, get the file size with a GET request instead of HEAD
      const response = await fetch(options.url);
      if (!response.ok) {
        throw new Error(`Failed to fetch parquet file: ${response.status} ${response.statusText}`);
      }

      const arrayBuffer = await response.arrayBuffer();
      setProgress(30);

      // Load metadata first
      const meta = await parquetMetadataAsync(arrayBuffer);
      const parquetMetadata: ParquetMetadata = {
        columns: meta.schema?.map(col => ({
          name: col.name || '',
          type: col.type || '',
          path: []
        })) || [],
        numRows: Number(meta.num_rows || 0),
        rowGroups: meta.row_groups?.length || 0,
        version: String(meta.version || '')
      };
      setMetadata(parquetMetadata);

      setProgress(50);

      // Read data - load all rows up to maxRows for time-series plotting
      const maxRowsToLoad = options.maxRows || Math.min(parquetMetadata.numRows, 10000); // Default limit for performance
      const result = await parquetReadObjects({
        file: arrayBuffer,
        columns: options.columns,
        rowStart: 0,
        rowEnd: maxRowsToLoad,
        rowFormat: 'object'
      });

      setProgress(90);
      setData(Array.isArray(result) ? result : []);
      setProgress(100);

    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to parse parquet file');
      console.error('Parquet parsing error:', err);
    } finally {
      setLoading(false);
    }
  }, [options.url, options.columns, options.maxRows]);

  useEffect(() => {
    if (options.url) {
      loadData();
    }
  }, [loadData, options.url]);

  return {
    data,
    metadata,
    loading,
    error,
    progress,
    loadData
  };
}
