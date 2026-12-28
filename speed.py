"""Optional response-only projection; the decoder still sees the entire prompt."""
def answer_only_loss(model, inputs, num_items_in_batch=None):
    import torch.nn.functional as F
    labels=inputs["labels"]
    mask=labels[:,1:].ne(-100)
    target=labels[:,1:][mask]
    if not target.numel():
        raise ValueError("No supervised tokens")
    base=model.get_base_model() if hasattr(model,"get_base_model") else model
    head=base.get_output_embeddings()
    if head is None:
        raise RuntimeError("No vocabulary projection")
    def select(module, args):
        h=args[0]
        if h.ndim!=3 or h.shape[:2]!=labels.shape:
            raise RuntimeError(f"Unexpected hidden shape {tuple(h.shape)}")
        return (h[:,:-1][mask], *args[1:])
    hook=head.register_forward_pre_hook(select)
    try:
        outputs=model(**{k:v for k,v in inputs.items() if k!="labels"},
                      use_cache=False)
    finally:
        hook.remove()
    logits=outputs.logits
    if logits.ndim!=2 or logits.shape[0]!=target.numel():
        raise RuntimeError(f"Response-only projection not applied: {tuple(logits.shape)}")
    loss=F.cross_entropy(logits.float(),target,reduction="sum")
    return loss/(target.numel() if num_items_in_batch is None else num_items_in_batch)

def response_trainer(trainer_cls):
    class ResponseTrainer(trainer_cls):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            # Trainer supplies the supervised-token denominator for the entire
            # gradient-accumulation group, not just each microbatch.
            self.model_accepts_loss_kwargs=True
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss=answer_only_loss(model,inputs,num_items_in_batch)
            return (loss,{"loss":loss}) if return_outputs else loss
    return ResponseTrainer
