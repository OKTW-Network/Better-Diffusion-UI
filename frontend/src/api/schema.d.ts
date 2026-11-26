/**
 * This file was auto-generated from the backend OpenAPI schema.
 * Re-run `pnpm gen:api` (with backend running) after backend API changes.
 */

export interface paths {
    "/api/health": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Health */
        get: operations["health_api_health_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/settings": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Get Settings */
        get: operations["get_settings_api_settings_get"];
        /** Update Settings */
        put: operations["update_settings_api_settings_put"];
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/models": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** List Models */
        get: operations["list_models_api_models_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/jobs": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Create Job */
        post: operations["create_job_api_jobs_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/jobs/{job_id}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Get Job */
        get: operations["get_job_api_jobs__job_id__get"];
        put?: never;
        post?: never;
        /** Cancel Job */
        delete: operations["cancel_job_api_jobs__job_id__delete"];
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/jobs/{job_id}/events": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Job Events
         * @description SSE: push the Job JSON whenever it changes; close once the job is finished.
         */
        get: operations["job_events_api_jobs__job_id__events_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/images": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** List Images */
        get: operations["list_images_api_images_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/images/{image_id}.png": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Get Image */
        get: operations["get_image_api_images__image_id__png_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
}
export type webhooks = Record<string, never>;
export interface components {
    schemas: {
        /** ArchitectureInfo */
        ArchitectureInfo: {
            /**
             * Id
             * @enum {string}
             */
            id: "sdxl" | "sdxl_split" | "anima" | "moss_image";
            /** Label */
            label: string;
            /** Default Config */
            default_config: string;
            /** Default Steps */
            default_steps: number;
            /** Default Cfg */
            default_cfg: number;
            /** Dimension Multiple */
            dimension_multiple: number;
            /** Slots */
            slots: components["schemas"]["ComponentSlot"][];
        };
        /** ComponentSlot */
        ComponentSlot: {
            /** Key */
            key: string;
            /** Label */
            label: string;
            /**
             * Folder
             * @enum {string}
             */
            folder: "checkpoints" | "diffusion_models" | "text_encoders" | "vae";
            /**
             * Required
             * @default true
             */
            required: boolean;
            /** Default Files */
            default_files?: string[];
        };
        /** DeviceInfo */
        DeviceInfo: {
            /** Torch */
            torch: string;
            /** Cuda */
            cuda: string | null;
            /** Hip */
            hip: string | null;
            /** Xpu */
            xpu: string | null;
            /** Gpu */
            gpu: string | null;
        };
        /** GenerateParams */
        GenerateParams: {
            /**
             * Architecture
             * @default sdxl
             * @enum {string}
             */
            architecture: "sdxl" | "sdxl_split" | "anima" | "moss_image";
            /** Components */
            components?: {
                [key: string]: string;
            };
            /** Config */
            config?: string | null;
            /** Prompt */
            prompt: string;
            /**
             * Negative Prompt
             * @default
             */
            negative_prompt: string;
            /**
             * Width
             * @default 1024
             */
            width: number;
            /**
             * Height
             * @default 1024
             */
            height: number;
            /**
             * Steps
             * @default 25
             */
            steps: number;
            /**
             * Cfg
             * @default 7
             */
            cfg: number;
            /**
             * Seed
             * @description random if omitted
             */
            seed?: number | null;
        };
        /** HTTPValidationError */
        HTTPValidationError: {
            /** Detail */
            detail?: components["schemas"]["ValidationError"][];
        };
        /** ImageMeta */
        ImageMeta: {
            /** Id */
            id: string;
            /** Created At */
            created_at: string;
            /** Model */
            model: string;
            /**
             * Architecture
             * @enum {string}
             */
            architecture: "sdxl" | "sdxl_split" | "anima" | "moss_image";
            /** Components */
            components: {
                [key: string]: string;
            };
            /** Config */
            config?: string | null;
            /** Prompt */
            prompt: string;
            /** Negative Prompt */
            negative_prompt: string;
            /** Width */
            width: number;
            /** Height */
            height: number;
            /** Steps */
            steps: number;
            /** Cfg */
            cfg: number;
            /** Seed */
            seed: number;
            /** Sampler */
            sampler: string;
            /** Duration Sec */
            duration_sec: number;
        };
        /** Job */
        Job: {
            /** Id */
            id: string;
            params: components["schemas"]["GenerateParams"];
            /**
             * Status
             * @default queued
             * @enum {string}
             */
            status: "queued" | "running" | "done" | "error" | "cancelled";
            /**
             * Step
             * @default 0
             */
            step: number;
            /** Total Steps */
            total_steps?: number | null;
            /** Message */
            message?: string | null;
            image?: components["schemas"]["ImageMeta"] | null;
            /** Error */
            error?: string | null;
        };
        /** ModelsCatalog */
        ModelsCatalog: {
            /** Models Dir */
            models_dir: string;
            /** Architectures */
            architectures: components["schemas"]["ArchitectureInfo"][];
            /** Files */
            files: {
                [key: string]: string[];
            };
            /** Configs */
            configs: string[];
        };
        /** SystemSettings */
        SystemSettings: {
            /**
             * Cpu Offload
             * @default off
             * @enum {string}
             */
            cpu_offload: "off" | "model" | "sequential";
        };
        /** ValidationError */
        ValidationError: {
            /** Location */
            loc: (string | number)[];
            /** Message */
            msg: string;
            /** Error Type */
            type: string;
            /** Input */
            input?: unknown;
            /** Context */
            ctx?: Record<string, never>;
        };
    };
    responses: never;
    parameters: never;
    requestBodies: never;
    headers: never;
    pathItems: never;
}
export type $defs = Record<string, never>;
export interface operations {
    health_api_health_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["DeviceInfo"];
                };
            };
        };
    };
    get_settings_api_settings_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["SystemSettings"];
                };
            };
        };
    };
    update_settings_api_settings_put: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["SystemSettings"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["SystemSettings"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    list_models_api_models_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ModelsCatalog"];
                };
            };
        };
    };
    create_job_api_jobs_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["GenerateParams"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Job"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    get_job_api_jobs__job_id__get: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                job_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Job"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    cancel_job_api_jobs__job_id__delete: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                job_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Job"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    job_events_api_jobs__job_id__events_get: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                job_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    list_images_api_images_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ImageMeta"][];
                };
            };
        };
    };
    get_image_api_images__image_id__png_get: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                image_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
}
