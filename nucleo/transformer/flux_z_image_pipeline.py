# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

import torch
from typing import Any, Callable
from diffusers import ZImagePipeline
try:
    from diffusers.pipelines.z_image.pipeline_z_image import calculate_shift, retrieve_timesteps, get_default_z_image_sigmas
except ImportError:
    from diffusers.pipelines.z_image.pipeline_z_image import calculate_shift, retrieve_timesteps
    def get_default_z_image_sigmas(num_inference_steps: int):
        return torch.linspace(1.0, 1.0 / num_inference_steps, num_inference_steps).tolist()
from diffusers.pipelines.z_image.pipeline_output import ZImagePipelineOutput

class FluxZImagePipeline(ZImagePipeline):
    def __init__(self, scheduler, vae, text_encoder, tokenizer, transformer):
        super().__init__(
            scheduler=scheduler,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            transformer=transformer,
        )
        # Register modules bypassing the strict type checks of diffusers
        self.register_modules(
            scheduler=scheduler,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            transformer=transformer,
        )

    @staticmethod
    def _patchify_latents(latents):
        batch_size, num_channels_latents, height, width = latents.shape
        latents = latents.view(batch_size, num_channels_latents, height // 2, 2, width // 2, 2)
        latents = latents.permute(0, 1, 3, 5, 2, 4)
        latents = latents.reshape(batch_size, num_channels_latents * 4, height // 2, width // 2)
        return latents

    @staticmethod
    def _unpatchify_latents(latents):
        batch_size, num_channels_latents, height, width = latents.shape
        latents = latents.reshape(batch_size, num_channels_latents // (2 * 2), 2, 2, height, width)
        latents = latents.permute(0, 1, 4, 2, 5, 3)
        latents = latents.reshape(batch_size, num_channels_latents // (2 * 2), height * 2, width * 2)
        return latents

    @staticmethod
    def _pack_latents(latents):
        batch_size, num_channels, height, width = latents.shape
        latents = latents.reshape(batch_size, num_channels, height * width).permute(0, 2, 1)
        return latents

    @staticmethod
    def _unpack_latents_with_ids(x, x_ids, height, width):
        x_list = []
        for data, pos in zip(x, x_ids):
            _, ch = data.shape
            h_ids = pos[:, 1].to(torch.int64)
            w_ids = pos[:, 2].to(torch.int64)
            
            flat_ids = h_ids * width + w_ids
            out = torch.zeros((height * width, ch), device=data.device, dtype=data.dtype)
            out.scatter_(0, flat_ids.unsqueeze(1).expand(-1, ch), data)
            out = out.view(height, width, ch).permute(2, 0, 1)
            x_list.append(out)
        return torch.stack(x_list, dim=0)

    @staticmethod
    def _prepare_latent_ids(latents):
        batch_size, _, height, width = latents.shape
        t = torch.arange(1)
        h = torch.arange(height)
        w = torch.arange(width)
        l = torch.arange(1)
        latent_ids = torch.cartesian_prod(t, h, w, l)
        latent_ids = latent_ids.unsqueeze(0).expand(batch_size, -1, -1)
        return latent_ids

    @staticmethod
    def _prepare_text_ids(x):
        B, L, _ = x.shape
        out_ids = []
        for i in range(B):
            t = torch.arange(1)
            h = torch.arange(1)
            w = torch.arange(1)
            l = torch.arange(L)
            coords = torch.cartesian_prod(t, h, w, l)
            out_ids.append(coords)
        return torch.stack(out_ids)

    @torch.no_grad()
    def __call__(
        self,
        prompt: str | list[str] = None,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int = 50,
        sigmas: list[float] | None = None,
        guidance_scale: float = 5.0,
        cfg_normalization: bool = False,
        cfg_truncation: float = 1.0,
        negative_prompt: str | list[str] | None = None,
        num_images_per_prompt: int | None = 1,
        generator: torch.Generator | list[torch.Generator] | None = None,
        latents: torch.FloatTensor | None = None,
        prompt_embeds: list[torch.FloatTensor] | None = None,
        negative_prompt_embeds: list[torch.FloatTensor] | None = None,
        output_type: str | None = "pil",
        return_dict: bool = True,
        joint_attention_kwargs: dict[str, Any] | None = None,
        callback_on_step_end: Callable[[int, int], None] | None = None,
        callback_on_step_end_tensor_inputs: list[str] = ["latents"],
        max_sequence_length: int = 512,
    ):
        height = height or 1024
        width = width or 1024

        vae_scale = self.vae_scale_factor * 2
        if height % vae_scale != 0:
            raise ValueError(
                f"Height must be divisible by {vae_scale} (got {height}). "
                f"Please adjust the height to a multiple of {vae_scale}."
            )
        if width % vae_scale != 0:
            raise ValueError(
                f"Width must be divisible by {vae_scale} (got {width}). "
                f"Please adjust the width to a multiple of {vae_scale}."
            )

        device = self._execution_device

        self._guidance_scale = guidance_scale
        self._joint_attention_kwargs = joint_attention_kwargs
        self._interrupt = False
        self._cfg_normalization = cfg_normalization
        self._cfg_truncation = cfg_truncation
        # 2. Define call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = len(prompt_embeds)

        # If prompt_embeds is provided and prompt is None, skip encoding
        if prompt_embeds is not None and prompt is None:
            if self.do_classifier_free_guidance and negative_prompt_embeds is None:
                raise ValueError(
                    "When `prompt_embeds` is provided without `prompt`, "
                    "`negative_prompt_embeds` must also be provided for classifier-free guidance."
                )
        else:
            (
                prompt_embeds,
                negative_prompt_embeds,
            ) = self.encode_prompt(
                prompt=prompt,
                negative_prompt=negative_prompt,
                do_classifier_free_guidance=self.do_classifier_free_guidance,
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=negative_prompt_embeds,
                device=device,
                max_sequence_length=max_sequence_length,
            )

        # 4. Prepare latent variables
        # Flux2Transformer2DModel expects packed input. SeFi-Image VAE outputs 32 channels.
        # Packing with 2x2 patch_size gives 128 channels (in_channels of transformer).
        num_channels_latents = self.transformer.in_channels // 4  # 32 channels

        latents = super().prepare_latents(
            batch_size * num_images_per_prompt,
            num_channels_latents,
            height,
            width,
            torch.float32,
            device,
            generator,
            latents,
        )

        latent_h = latents.shape[2]
        latent_w = latents.shape[3]

        # Patchify latents [B, 32, H, W] -> [B, 128, H//2, W//2]
        latents = self._patchify_latents(latents)

        # Generate latent_ids [B, Seq, 4]
        latent_ids = self._prepare_latent_ids(latents).to(device)

        # Pack latents [B, 128, H//2, W//2] -> [B, Seq, 128]
        packed_latents = self._pack_latents(latents)
        image_seq_len = packed_latents.shape[1]

        # Convertir prompt_embeds y negative_prompt_embeds a tensores 3D estándar [B, Seq, Dim]
        def prepare_embeds(embeds):
            if isinstance(embeds, list):
                processed = []
                for emb in embeds:
                    if emb.ndim == 2:
                        emb = emb.unsqueeze(0)
                    processed.append(emb)
                if len(processed) > 0:
                    max_seq = max(emb.shape[1] for emb in processed)
                    padded = []
                    for emb in processed:
                        if emb.shape[1] < max_seq:
                            pad_seq = torch.zeros(
                                emb.shape[0], max_seq - emb.shape[1], emb.shape[2],
                                dtype=emb.dtype, device=emb.device
                            )
                            emb = torch.cat([emb, pad_seq], dim=1)
                        padded.append(emb)
                    return torch.cat(padded, dim=0)
                else:
                    target_dim = getattr(self.transformer.config, "joint_attention_dim", 7680)
                    return torch.zeros(1, 0, target_dim, device=device, dtype=self.transformer.dtype)
            elif torch.is_tensor(embeds):
                if embeds.ndim == 2:
                    embeds = embeds.unsqueeze(0)
                return embeds
            return embeds

        prompt_embeds_tensor = prepare_embeds(prompt_embeds)
        neg_prompt_embeds_tensor = prepare_embeds(negative_prompt_embeds)

        # Rellenar (padding) la dimensión del feature dinámicamente según el modelo
        def pad_embeds(emb):
            if emb is not None:
                dim = emb.shape[-1]
                target_dim = getattr(self.transformer.config, "joint_attention_dim", 7680)
                if dim < target_dim:
                    padding = torch.zeros(
                        emb.shape[0], emb.shape[1], target_dim - dim,
                        dtype=emb.dtype, device=emb.device
                    )
                    emb = torch.cat([emb, padding], dim=-1)
            return emb

        prompt_embeds_tensor = pad_embeds(prompt_embeds_tensor)
        neg_prompt_embeds_tensor = pad_embeds(neg_prompt_embeds_tensor)

        # Repetir prompt_embeds para num_images_per_prompt
        if num_images_per_prompt > 1:
            if prompt_embeds_tensor is not None:
                prompt_embeds_tensor = prompt_embeds_tensor.repeat_interleave(num_images_per_prompt, dim=0)
            if self.do_classifier_free_guidance and neg_prompt_embeds_tensor is not None:
                neg_prompt_embeds_tensor = neg_prompt_embeds_tensor.repeat_interleave(num_images_per_prompt, dim=0)

        actual_batch_size = batch_size * num_images_per_prompt

        # Preparar latent_image_ids y text_ids
        text_ids = self._prepare_text_ids(prompt_embeds_tensor).to(device=device, dtype=self.transformer.dtype)

        # 5. Prepare timesteps
        mu = calculate_shift(
            image_seq_len,
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 1.15),
        )
        if sigmas is None:
            sigmas = get_default_z_image_sigmas(num_inference_steps)
        scheduler_kwargs = {"mu": mu}
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler,
            num_inference_steps,
            device,
            sigmas=sigmas,
            **scheduler_kwargs,
        )
        num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
        self._num_timesteps = len(timesteps)

        self.scheduler.set_begin_index(0)

        # Check if we are running Flux2SEFITransformer2DModel
        is_sefi = self.transformer.__class__.__name__ == "Flux2SEFITransformer2DModel"

        if is_sefi:
            delta_t = 0.1
            u_base_unit = torch.linspace(0.0, 1.0, steps=num_inference_steps + 1, dtype=torch.float32)
            u_sem_raw_schedule = u_base_unit * (1.0 + delta_t)

            # El runner oficial de SEFI NO usa 'u' (fraccion 0..1) directamente como
            # paso del ODE (dt). Convierte 'u' a un sigma real indexando la tabla
            # completa de entrenamiento del scheduler: sigmas[u * (num_train_steps-1)].
            # Esa tabla normalmente no es lineal en 'u', asi que usar 'u_cur - u_next'
            # como dt (como hacia este codigo antes) integra el ODE con el tamano de
            # paso equivocado en cada iteracion -- en un modelo turbo de pocos pasos
            # esto se acumula rapido y produce salidas borrosas/subcocidas.
            # Se instancia un scheduler nuevo (misma clase/config que self.scheduler)
            # SIN el shift 'mu' de Z-Image (que no aplica a la arquitectura SEFI) para
            # obtener su tabla sigma nativa de entrenamiento.
            _sefi_sigma_sched = self.scheduler.__class__.from_config(self.scheduler.config)
            _sefi_num_train_steps = int(_sefi_sigma_sched.config.num_train_timesteps)
            _sefi_full_sigmas = _sefi_sigma_sched.sigmas.to(device=device, dtype=torch.float32)

            def _sefi_u_to_sigma(u_val: float) -> float:
                idx = int(min(max(round(u_val * (_sefi_num_train_steps - 1)), 0), _sefi_num_train_steps - 1))
                return float(_sefi_full_sigmas[idx].item())

        if self.do_classifier_free_guidance and self._cfg_truncation is not None and float(self._cfg_truncation) <= 1:
            _precomputed_t_norms = ((1000 - timesteps.float()) / 1000).tolist()
        else:
            _precomputed_t_norms = None

        # 6. Denoising loop
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                current_guidance_scale = self.guidance_scale
                if _precomputed_t_norms is not None:
                    if _precomputed_t_norms[i] > self._cfg_truncation:
                        current_guidance_scale = 0.0

                apply_cfg = self.do_classifier_free_guidance and current_guidance_scale > 0

                if is_sefi:
                    # SEFI dual-timestep setup
                    u_sem_raw_cur = u_sem_raw_schedule[i]
                    u_sem_raw_next = u_sem_raw_schedule[i + 1]

                    u_tex_cur = torch.clamp(u_sem_raw_cur - delta_t, min=0.0, max=1.0)
                    u_sem_cur = torch.clamp(u_sem_raw_cur, max=1.0)
                    u_tex_next = torch.clamp(u_sem_raw_next - delta_t, min=0.0, max=1.0)
                    u_sem_next = torch.clamp(u_sem_raw_next, max=1.0)

                    t_sem = (1.0 - u_sem_cur).expand(packed_latents.shape[0]).to(device=packed_latents.device, dtype=packed_latents.dtype)
                    t_tex = (1.0 - u_tex_cur).expand(packed_latents.shape[0]).to(device=packed_latents.device, dtype=packed_latents.dtype)

                    if apply_cfg:
                        latents_typed = packed_latents.to(self.transformer.dtype)
                        latent_model_input = latents_typed.repeat(2, 1, 1)
                        prompt_embeds_model_input = torch.cat([prompt_embeds_tensor, neg_prompt_embeds_tensor], dim=0)
                        t_sem_input = t_sem.repeat(2)
                        t_tex_input = t_tex.repeat(2)
                        latent_image_ids = latent_ids.repeat(2, 1, 1)
                        text_ids_input = text_ids.repeat(2, 1, 1)
                    else:
                        latent_model_input = packed_latents.to(self.transformer.dtype)
                        prompt_embeds_model_input = prompt_embeds_tensor
                        t_sem_input = t_sem
                        t_tex_input = t_tex
                        latent_image_ids = latent_ids
                        text_ids_input = text_ids

                    model_out = self.transformer(
                        hidden_states=latent_model_input,
                        timestep_sem=t_sem_input,
                        timestep_tex=t_tex_input,
                        encoder_hidden_states=prompt_embeds_model_input,
                        img_ids=latent_image_ids.to(self.transformer.dtype),
                        txt_ids=text_ids_input.to(self.transformer.dtype),
                        joint_attention_kwargs=None,
                    )
                else:
                    timestep = t.expand(packed_latents.shape[0]).to(packed_latents.dtype) / 1000
                    if apply_cfg:
                        latents_typed = packed_latents.to(self.transformer.dtype)
                        latent_model_input = latents_typed.repeat(2, 1, 1)
                        prompt_embeds_model_input = torch.cat([prompt_embeds_tensor, neg_prompt_embeds_tensor], dim=0)
                        timestep_model_input = timestep.repeat(2)
                        latent_image_ids = latent_ids.repeat(2, 1, 1)
                        text_ids_input = text_ids.repeat(2, 1, 1)
                    else:
                        latent_model_input = packed_latents.to(self.transformer.dtype)
                        prompt_embeds_model_input = prompt_embeds_tensor
                        timestep_model_input = timestep
                        latent_image_ids = latent_ids
                        text_ids_input = text_ids

                    model_out = self.transformer(
                        hidden_states=latent_model_input,
                        encoder_hidden_states=prompt_embeds_model_input,
                        timestep=timestep_model_input,
                        img_ids=latent_image_ids.to(self.transformer.dtype),
                        txt_ids=text_ids_input.to(self.transformer.dtype),
                        return_dict=False
                    )[0]

                if apply_cfg:
                    pos_out, neg_out = model_out.chunk(2, dim=0)
                    noise_pred = pos_out + current_guidance_scale * (pos_out - neg_out)

                    if self._cfg_normalization and float(self._cfg_normalization) > 0.0:
                        ori_pos_norm = torch.linalg.vector_norm(pos_out, dim=(1, 2), keepdim=True)
                        new_pos_norm = torch.linalg.vector_norm(noise_pred, dim=(1, 2), keepdim=True)
                        max_new_norm = ori_pos_norm * float(self._cfg_normalization)
                        noise_pred = torch.where(
                            new_pos_norm > max_new_norm,
                            noise_pred * (max_new_norm / new_pos_norm),
                            noise_pred
                        )
                else:
                    noise_pred = model_out

                # Actualizar el latente empaquetado x_t -> x_t-1
                if is_sefi:
                    sigma_sem_cur = _sefi_u_to_sigma(float(u_sem_cur.item()))
                    sigma_sem_next = _sefi_u_to_sigma(float(u_sem_next.item()))
                    sigma_tex_cur = _sefi_u_to_sigma(float(u_tex_cur.item()))
                    sigma_tex_next = _sefi_u_to_sigma(float(u_tex_next.item()))

                    dt_sem = sigma_sem_next - sigma_sem_cur
                    dt_tex = sigma_tex_next - sigma_tex_cur

                    if i == 0:
                        print(f"  [SEFI DEBUG] step0 u_sem_cur={float(u_sem_cur.item()):.4f} -> sigma={sigma_sem_cur:.4f} | "
                              f"u_sem_next={float(u_sem_next.item()):.4f} -> sigma={sigma_sem_next:.4f} | dt_sem={dt_sem:.4f}")
                        print(f"  [SEFI DEBUG] step0 u_tex_cur={float(u_tex_cur.item()):.4f} -> sigma={sigma_tex_cur:.4f} | "
                              f"u_tex_next={float(u_tex_next.item()):.4f} -> sigma={sigma_tex_next:.4f} | dt_tex={dt_tex:.4f}")

                    vel_sem = noise_pred[:, :, :16]
                    vel_tex = noise_pred[:, :, 16:]
                    lat_sem = packed_latents[:, :, :16]
                    lat_tex = packed_latents[:, :, 16:]

                    lat_sem = lat_sem + dt_sem * vel_sem.to(packed_latents.dtype)
                    lat_tex = lat_tex + dt_tex * vel_tex.to(packed_latents.dtype)
                    packed_latents = torch.cat([lat_sem, lat_tex], dim=-1)
                else:
                    packed_latents = self.scheduler.step(noise_pred.to(torch.float32), t, packed_latents, return_dict=False)[0]
                
                assert packed_latents.dtype == torch.float32

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    # Desempaquetado temporal para el callback
                    temp_lat = self._unpack_latents_with_ids(packed_latents, latent_ids, latent_h // 2, latent_w // 2)
                    if hasattr(self.vae, "bn"):
                        temp_bn_mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(temp_lat.device, temp_lat.dtype)
                        temp_bn_std = torch.sqrt(self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps).to(
                            temp_lat.device, temp_lat.dtype
                        )
                        num_tex_channels = temp_bn_mean.shape[1]  # 128
                        temp_lat[:, -num_tex_channels:] = temp_lat[:, -num_tex_channels:] * temp_bn_std + temp_bn_mean
                    temp_lat = self._unpatchify_latents(temp_lat)
                    
                    for k in callback_on_step_end_tensor_inputs:
                        if k == "latents":
                            callback_kwargs[k] = temp_lat
                        else:
                            callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                    if "latents" in callback_outputs:
                        new_lat = callback_outputs["latents"]
                        new_lat = self._patchify_latents(new_lat)
                        if hasattr(self.vae, "bn"):
                            temp_bn_mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(new_lat.device, new_lat.dtype)
                            temp_bn_std = torch.sqrt(self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps).to(
                                new_lat.device, new_lat.dtype
                            )
                            num_tex_channels = temp_bn_mean.shape[1]  # 128
                            new_lat[:, -num_tex_channels:] = (new_lat[:, -num_tex_channels:] - temp_bn_mean) / temp_bn_std
                        packed_latents = self._pack_latents(new_lat)

                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    progress_bar.update()

        # Desempaquetar los latentes al final de la difusión
        latents = self._unpack_latents_with_ids(packed_latents, latent_ids, latent_h // 2, latent_w // 2)

        if is_sefi:
            # SEFI concatena canales semanticos + textura en el mismo tensor patchified
            # (ej. 16 semanticos + 128 de textura = 144). _unpatchify_latents agrupa el
            # canal en bloques de 4 asumiendo que TODOS pertenecen a la misma cuadricula
            # espacial 2x2 de un unico VAE — mezclar semanticos y textura ahi antes de
            # separarlos destruye la estructura espacial (produce el borron/degradado).
            # Por eso aqui se recorta a los canales de textura ANTES de desempaquetar,
            # igual que hace sefi.modeling.texture_latent_codec.decode_texture en el
            # repositorio oficial (slice -> denorm BN -> unpatchify), no despues.
            vae_channels = getattr(self.vae.config, "latent_channels", 32)
            texture_channels_patchified = vae_channels * 4
            latents = latents[:, -texture_channels_patchified:]

            if hasattr(self.vae, "bn"):
                bn_mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(latents.device, latents.dtype)
                bn_std = torch.sqrt(self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps).to(
                    latents.device, latents.dtype
                )
                latents = latents * bn_std + bn_mean

            latents = self._unpatchify_latents(latents)
        else:
            # Aplicar los parámetros de normalización VAE batch norm si existen
            if hasattr(self.vae, "bn"):
                latents_bn_mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(latents.device, latents.dtype)
                latents_bn_std = torch.sqrt(self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps).to(
                    latents.device, latents.dtype
                )
                num_tex_channels = latents_bn_mean.shape[1]  # 128
                latents[:, -num_tex_channels:] = latents[:, -num_tex_channels:] * latents_bn_std + latents_bn_mean

            # Unpatchify a canales originales de la VAE [B, 32, H, W]
            latents = self._unpatchify_latents(latents)

            # PARCHE DE ROBUSTEZ: Quedarse únicamente con los canales de textura esperados por el VAE
            # (descartando los canales semánticos adicionales del modelo 1B)
            vae_channels = getattr(self.vae.config, "latent_channels", 32)
            if latents.shape[1] > vae_channels:
                latents = latents[:, -vae_channels:]

        if output_type == "latent":
            image = latents
        else:
            # enable_vae_tiling() activa el flag use_tiling en el VAE --
            # decode() enruta automáticamente a tiled_decode() internamente cuando está activo.
            image = self.vae.decode(latents, return_dict=False)[0]
            image = self.image_processor.postprocess(image, output_type=output_type)

        self.maybe_free_model_hooks()

        if not return_dict:
            return (image,)

        return ZImagePipelineOutput(images=image)
