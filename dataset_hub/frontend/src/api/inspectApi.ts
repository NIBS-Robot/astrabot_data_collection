const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL || 'http://localhost:8000';

export interface InspectionParameters {
  episodes?: number[];
  sampling_rate?: number;
}

export interface ComputeInspectionRequest {
  dataset_path: string;
  inspection_type: string;
  force_refresh?: boolean;
  parameters?: InspectionParameters;
}

export interface ComputeInspectionResponse {
  computation_id: string | null;
  status: 'cached' | 'started' | 'already_running';
  cached_result?: {
    result_path: string;
    computed_at: string;
    computation_time_seconds: number;
    stale: boolean;
    parameters: InspectionParameters;
  };
  message?: string;
}

export interface ComputationStatus {
  computation_id: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  progress: number;
  message?: string;
  dataset_path: string;
  inspection_type: string;
  started_at: string;
  completed_at?: string;
  result_path?: string;
  error?: string;
}

export interface InspectionResult {
  status: 'available' | 'computing' | 'not_found';
  result?: {
    result_path: string;
    computed_at: string;
    computation_time_seconds: number;
    stale: boolean;
    parameters: InspectionParameters;
  };
  computation_id?: string;
}

class InspectApi {
  private baseUrl: string;

  constructor() {
    this.baseUrl = `${API_BASE_URL}/api/v1/inspect`;
  }

  async computeInspection(request: ComputeInspectionRequest): Promise<ComputeInspectionResponse> {
    const response = await fetch(`${this.baseUrl}/compute`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(request),
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    return response.json();
  }

  async getInspectionResult(datasetPath: string, inspectionType: string): Promise<InspectionResult> {
    const url = new URL(`${this.baseUrl}/result`);
    url.searchParams.set('dataset_path', datasetPath);
    url.searchParams.set('inspection_type', inspectionType);

    const response = await fetch(url.toString());

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    return response.json();
  }

  async getComputationStatus(computationId: string): Promise<ComputationStatus> {
    const response = await fetch(`${this.baseUrl}/status/${computationId}`);

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    return response.json();
  }

  async deleteCache(datasetPath: string, inspectionType: string): Promise<void> {
    const url = new URL(`${this.baseUrl}/cache`);
    url.searchParams.set('dataset_path', datasetPath);
    url.searchParams.set('inspection_type', inspectionType);

    const response = await fetch(url.toString(), {
      method: 'DELETE',
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
  }

  getDownloadUrl(resultPath: string): string {
    return `${this.baseUrl}/download/${resultPath}`;
  }

  getRrdUrl(resultPath: string): string {
    // For the Rerun viewer, we need the direct file URL
    return `${API_BASE_URL}/api/v1/files/${resultPath}/stream`;
  }
}

export const inspectApi = new InspectApi();
