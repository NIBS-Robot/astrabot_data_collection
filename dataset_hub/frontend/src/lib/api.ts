import { DirectoryListingResponse, ApiError, DatasetResponse, EpisodeResponse, UpdateEpisodeRequest, UpdateEpisodeResponse, AllEpisodesResponse, BulkUpdateEpisodesRequest, BulkUpdateEpisodesResponse, User, BranchCreateRequest, BranchCreateResponse, BranchListResponse, BranchInfo, CommitHistoryResponse, CommitDetailsResponse, RepoListResponse, RepoInspectionType, RepoComputeRequest, RepoInspectionStatusResponse, RepoInspectionResultResponse, RepoInspectionListItem, DatasetSummaryMeta } from '@/types/api';

const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL || 'http://localhost:8000';

class ApiClient {
  private baseUrl: string;
  private token: string | null = null;

  constructor(baseUrl: string = API_BASE_URL) {
    this.baseUrl = baseUrl;
    // Load token from localStorage on client side
    if (typeof window !== 'undefined') {
      this.token = localStorage.getItem('auth_token');
    }
  }

  setToken(token: string | null) {
    this.token = token;
    if (typeof window !== 'undefined') {
      if (token) {
        localStorage.setItem('auth_token', token);
      } else {
        localStorage.removeItem('auth_token');
      }
    }
  }

  private getHeaders(): HeadersInit {
    const headers: HeadersInit = {
      'Content-Type': 'application/json',
    };

    if (this.token) {
      headers['Authorization'] = `Bearer ${this.token}`;
    }

    return headers;
  }

  async listRepositories(): Promise<RepoListResponse> {
    const url = new URL('api/v1/repos/list', this.baseUrl);
    const response = await fetch(url.toString(), { method: 'GET', headers: this.getHeaders() });
    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }
    return response.json();
  }

  async listDirectory(path: string, recursive: boolean = false): Promise<DirectoryListingResponse> {
    const url = new URL(`api/v1/files/${path}`, this.baseUrl);
    url.searchParams.set('recursive', recursive.toString());

    const response = await fetch(url.toString());

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  async getFileStreamUrl(path: string): Promise<string> {
    // Fetch presigned URL for direct S3 access (better performance for videos)
    const url = new URL(`api/v1/files/${path}/stream-presigned`, this.baseUrl);
    url.searchParams.set('redirect', 'false');

    const response = await fetch(url.toString(), {
      method: 'GET',
      headers: this.getHeaders(),
    });

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    const data = await response.json();
    return data.url;
  }

  async getFileStreamUrlWithDataset(datasetPath: string, relativePath: string): Promise<string> {
    // Fetch presigned URL for direct S3 access (better performance for videos)
    return this.getFileStreamUrl(`${datasetPath}/${relativePath}`);
  }

  // Parquet files use backend streaming for consistent ETag handling
  getParquetStreamUrl(path: string): string {
    return `${this.baseUrl}/api/v1/files/${path}/stream`;
  }

  getParquetStreamUrlWithDataset(datasetPath: string, relativePath: string): string {
    return `${this.baseUrl}/api/v1/files/${datasetPath}/${relativePath}/stream`;
  }

  // Legacy method for direct backend streaming if needed
  getDirectStreamUrl(path: string): string {
    return `${this.baseUrl}/api/v1/files/${path}/stream`;
  }

  async getDataset(path: string): Promise<DatasetResponse> {
    const url = new URL(`api/v1/dataset/${path}`, this.baseUrl);

    const response = await fetch(url.toString());

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  async getEpisode(datasetPath: string, episodeId: string): Promise<EpisodeResponse> {
    const url = new URL(`api/v1/dataset/${datasetPath}/episodes/${episodeId}`, this.baseUrl);

    const response = await fetch(url.toString());

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  async getAllEpisodes(datasetPath: string): Promise<AllEpisodesResponse> {
    const url = new URL(`api/v1/dataset/${datasetPath}/episodes`, this.baseUrl);

    const response = await fetch(url.toString());

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  async updateEpisode(datasetPath: string, episodeId: string, updateData: UpdateEpisodeRequest): Promise<UpdateEpisodeResponse> {
    const url = new URL(`api/v1/dataset/${datasetPath}/episodes/${episodeId}`, this.baseUrl);

    const response = await fetch(url.toString(), {
      method: 'PUT',
      headers: this.getHeaders(),
      body: JSON.stringify(updateData),
    });

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  async bulkUpdateEpisodes(datasetPath: string, updateData: BulkUpdateEpisodesRequest): Promise<BulkUpdateEpisodesResponse> {
    const url = new URL(`api/v1/dataset/${datasetPath}/episodes/bulk`, this.baseUrl);

    const response = await fetch(url.toString(), {
      method: 'PUT',
      headers: this.getHeaders(),
      body: JSON.stringify(updateData),
    });

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  // Authentication methods (SSO only)

  async getProfile(): Promise<User> {
    const url = new URL('api/v1/auth/profile', this.baseUrl);

    const response = await fetch(url.toString(), {
      method: 'GET',
      headers: this.getHeaders(),
    });

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  async verifyToken(): Promise<{ valid: boolean; email?: string }> {
    if (!this.token) {
      return { valid: false };
    }

    const url = new URL('api/v1/auth/verify', this.baseUrl);

    try {
      const response = await fetch(url.toString(), {
        method: 'POST',
        headers: this.getHeaders(),
      });

      if (!response.ok) {
        return { valid: false };
      }

      return response.json();
    } catch {
      return { valid: false };
    }
  }

  logout() {
    this.setToken(null);
  }

  // Branch management methods
  async createBranch(repo: string, request: BranchCreateRequest): Promise<BranchCreateResponse> {
    const url = new URL('api/v1/branches/create', this.baseUrl);
    url.searchParams.set('repo', repo);

    const response = await fetch(url.toString(), {
      method: 'POST',
      headers: this.getHeaders(),
      body: JSON.stringify(request),
    });

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  async listBranches(repo: string, prefix?: string): Promise<BranchListResponse> {
    const url = new URL('api/v1/branches/list', this.baseUrl);
    url.searchParams.set('repo', repo);
    if (prefix) {
      url.searchParams.set('prefix', prefix);
    }

    const response = await fetch(url.toString(), {
      method: 'GET',
      headers: this.getHeaders(),
    });

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  async getBranch(repo: string, branchName: string): Promise<BranchInfo> {
    const url = new URL(`api/v1/branches/${branchName}`, this.baseUrl);
    url.searchParams.set('repo', repo);

    const response = await fetch(url.toString(), {
      method: 'GET',
      headers: this.getHeaders(),
    });

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  async getCommitHistory(repo: string, branchName: string, datasetPath?: string, limit: number = 50): Promise<CommitHistoryResponse> {
    const url = new URL(`api/v1/branches/${branchName}/commits`, this.baseUrl);
    url.searchParams.set('repo', repo);
    if (datasetPath) {
      url.searchParams.set('dataset_path', datasetPath);
    }
    url.searchParams.set('limit', limit.toString());

    const response = await fetch(url.toString(), {
      method: 'GET',
      headers: this.getHeaders(),
    });

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  async getCommitDetails(repo: string, branchName: string, commitId: string): Promise<CommitDetailsResponse> {
    const url = new URL(`api/v1/branches/${branchName}/commits/${commitId}`, this.baseUrl);
    url.searchParams.set('repo', repo);

    const response = await fetch(url.toString(), {
      method: 'GET',
      headers: this.getHeaders(),
    });

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  // Repo Inspection API methods
  async getRepoInspectionTypes(): Promise<RepoInspectionType[]> {
    const url = new URL('api/repo_inspection/types', this.baseUrl);
    const response = await fetch(url.toString(), {
      method: 'GET',
      headers: this.getHeaders(),
    });

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  async computeRepoInspection(request: RepoComputeRequest): Promise<RepoInspectionStatusResponse> {
    const url = new URL('api/repo_inspection/compute', this.baseUrl);
    const response = await fetch(url.toString(), {
      method: 'POST',
      headers: this.getHeaders(),
      body: JSON.stringify(request),
    });

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  async getRepoInspectionStatus(repo: string, branch: string, inspectionType: string): Promise<RepoInspectionStatusResponse> {
    const url = new URL('api/repo_inspection/status', this.baseUrl);
    url.searchParams.set('repo', repo);
    url.searchParams.set('branch', branch);
    url.searchParams.set('inspection_type', inspectionType);

    const response = await fetch(url.toString(), {
      method: 'GET',
      headers: this.getHeaders(),
    });

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  async getRepoInspectionResult(repo: string, branch: string, inspectionType: string): Promise<RepoInspectionResultResponse> {
    const url = new URL('api/repo_inspection/result', this.baseUrl);
    url.searchParams.set('repo', repo);
    url.searchParams.set('branch', branch);
    url.searchParams.set('inspection_type', inspectionType);

    const response = await fetch(url.toString(), {
      method: 'GET',
      headers: this.getHeaders(),
    });

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  async listRepoInspections(repo: string, branch: string): Promise<RepoInspectionListItem[]> {
    const url = new URL('api/repo_inspection/list', this.baseUrl);
    url.searchParams.set('repo', repo);
    url.searchParams.set('branch', branch);

    const response = await fetch(url.toString(), {
      method: 'GET',
      headers: this.getHeaders(),
    });

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  async deleteRepoInspectionResult(repo: string, branch: string, inspectionType: string): Promise<{ message: string }> {
    const url = new URL('api/repo_inspection/result', this.baseUrl);
    url.searchParams.set('repo', repo);
    url.searchParams.set('branch', branch);
    url.searchParams.set('inspection_type', inspectionType);

    const response = await fetch(url.toString(), {
      method: 'DELETE',
      headers: this.getHeaders(),
    });

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  async getDatasetSummary(repo: string, branch: string): Promise<DatasetSummaryMeta> {
    const url = new URL('api/repo_inspection/dataset_summary', this.baseUrl);
    url.searchParams.set('repo', repo);
    url.searchParams.set('branch', branch);

    const response = await fetch(url.toString(), {
      method: 'GET',
      headers: this.getHeaders(),
    });

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  // Parquet editing method (server-side)
  async editParquetFile(
    path: string,
    sqlStatements: string[],
    commitMessage?: string,
    branch: string = 'main'
  ): Promise<{ success: boolean; path: string; size: number; commit_id?: string; message: string }> {
    const url = new URL(`api/v1/files/${path}/edit-parquet`, this.baseUrl);
    if (commitMessage) {
      url.searchParams.set('commit_message', commitMessage);
    }
    url.searchParams.set('branch', branch);

    const response = await fetch(url.toString(), {
      method: 'POST',
      headers: this.getHeaders(),
      body: JSON.stringify(sqlStatements),
    });

    if (!response.ok) {
      const error: ApiError = await response.json();
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    return response.json();
  }

  // File upload method
  async uploadFile(
    path: string,
    file: Blob | File,
    commitMessage?: string,
    branch: string = 'main',
    onProgress?: (loaded: number, total: number) => void
  ): Promise<{ success: boolean; path: string; size: number; commit_id?: string; message: string }> {
    const url = new URL(`api/v1/files/${path}/upload`, this.baseUrl);
    if (commitMessage) {
      url.searchParams.set('commit_message', commitMessage);
    }
    url.searchParams.set('branch', branch);

    const formData = new FormData();
    formData.append('file', file);

    // Use XMLHttpRequest for progress tracking
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();

      // Track upload progress
      if (onProgress) {
        xhr.upload.addEventListener('progress', (event) => {
          if (event.lengthComputable) {
            onProgress(event.loaded, event.total);
          }
        });
      }

      // Handle completion
      xhr.addEventListener('load', () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            const result = JSON.parse(xhr.responseText);
            resolve(result);
          } catch (error) {
            reject(new Error('Failed to parse response'));
          }
        } else {
          try {
            const error: ApiError = JSON.parse(xhr.responseText);
            reject(new Error(error.detail || `HTTP ${xhr.status}`));
          } catch {
            reject(new Error(`HTTP ${xhr.status}`));
          }
        }
      });

      // Handle errors
      xhr.addEventListener('error', () => {
        reject(new Error('Network error'));
      });

      xhr.addEventListener('abort', () => {
        reject(new Error('Upload aborted'));
      });

      // Setup request
      xhr.open('PUT', url.toString());

      // Set authorization header if token exists
      if (this.token) {
        xhr.setRequestHeader('Authorization', `Bearer ${this.token}`);
      }

      // Send request
      xhr.send(formData);
    });
  }
}

export const apiClient = new ApiClient();
