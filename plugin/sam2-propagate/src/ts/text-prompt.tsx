// Copyright (C) 2026
//
// SPDX-License-Identifier: MIT

import React, { useEffect, useRef, useState } from 'react';
import Alert from 'antd/lib/alert';
import Button from 'antd/lib/button';
import Form from 'antd/lib/form';
import Input from 'antd/lib/input';
import Modal from 'antd/lib/modal';
import Radio from 'antd/lib/radio';
import Select from 'antd/lib/select';
import { Label, LabelType } from 'cvat-core-wrapper';
import { OutputKind } from './plan';
import { promptCapabilities, runTextPrompt, TextPromptMatch } from './service';

interface TextPromptDialogProps {
    jobId: number;
    frame: number;
    org: string;
    labels: Label[];
    addShapes: (matches: TextPromptMatch[], labelId: number) => Promise<void>;
    onClose: () => void;
}

function labelsForOutput(labels: Label[], output: OutputKind): Label[] {
    const type = output === 'polygon' ? LabelType.POLYGON : LabelType.MASK;
    return labels.filter((label) => label.type === LabelType.ANY || label.type === type);
}

export default function TextPromptDialog(props: TextPromptDialogProps): JSX.Element {
    const {
        jobId, frame, org, labels, addShapes, onClose,
    } = props;
    const [supported, setSupported] = useState<boolean | null>(null);
    const [prompt, setPrompt] = useState('');
    const [output, setOutput] = useState<OutputKind>(() => (labelsForOutput(labels, 'mask').length ? 'mask' : 'polygon'));
    const [selectedLabel, setSelectedLabel] = useState<number>();
    const [matches, setMatches] = useState<TextPromptMatch[] | null>(null);
    const [busy, setBusy] = useState(false);
    const [adding, setAdding] = useState(false);
    const [error, setError] = useState('');
    const request = useRef<AbortController | null>(null);
    const compatibleLabels = labelsForOutput(labels, output);
    const labelId = compatibleLabels.length === 1 ? compatibleLabels[0].id :
        compatibleLabels.find((label) => label.id === selectedLabel)?.id;
    const shapeCount = matches?.length ?? 0;
    const shapeName = shapeCount === 1 ? output : `${output}s`;

    useEffect(() => {
        const controller = new AbortController();
        promptCapabilities(controller.signal).then(setSupported).catch((reason: Error) => {
            if (!controller.signal.aborted) setError(reason.message);
        });
        return () => {
            controller.abort();
            request.current?.abort();
        };
    }, []);

    const findShapes = async (): Promise<void> => {
        const controller = new AbortController();
        request.current = controller;
        setBusy(true);
        setError('');
        setMatches(null);
        try {
            setMatches(await runTextPrompt({
                job_id: jobId, frame, org, text_prompt: prompt.trim(), output,
            }, controller.signal));
        } catch (reason) {
            if (!controller.signal.aborted) setError((reason as Error).message);
        } finally {
            request.current = null;
            if (!controller.signal.aborted) setBusy(false);
        }
    };

    const add = async (): Promise<void> => {
        if (!matches?.length || labelId === undefined) return;
        setAdding(true);
        setError('');
        try {
            await addShapes(matches, labelId);
            onClose();
        } catch (reason) {
            setError((reason as Error).message);
            setAdding(false);
        }
    };

    return (
        <Modal
            open
            title={`Segment frame ${frame} with text`}
            maskClosable={false}
            closable={!adding}
            keyboard={!adding}
            onCancel={onClose}
            footer={[
                <Button key='close' disabled={adding} onClick={onClose}>{busy ? 'Cancel' : 'Close'}</Button>,
                <Button
                    key='find'
                    type={matches?.length ? 'default' : 'primary'}
                    loading={busy}
                    disabled={!supported || !prompt.trim() || !compatibleLabels.length || busy || adding}
                    onClick={findShapes}
                >
                    {`Find ${output}s`}
                </Button>,
                matches?.length ? (
                    <Button key='add' type='primary' loading={adding} disabled={labelId === undefined} onClick={add}>
                        {shapeCount === 1 ? `Add ${shapeName}` : `Add ${shapeCount} ${shapeName}`}
                    </Button>
                ) : null,
            ]}
        >
            {error && <Alert type='error' showIcon message={error} />}
            {supported === false && <Alert type='info' showIcon message='Text prompts require a SAM 3.1 deployment.' />}
            {supported === null && !error && <p>Checking model support…</p>}
            {supported && (
                <Form layout='vertical'>
                    <Form.Item label='Describe the objects to segment' htmlFor='sam-text-prompt'>
                        <Input
                            id='sam-text-prompt'
                            placeholder='e.g. red bicycle'
                            maxLength={256}
                            value={prompt}
                            disabled={busy || adding}
                            onChange={(event) => {
                                setPrompt(event.target.value);
                                setMatches(null);
                                setError('');
                            }}
                        />
                    </Form.Item>
                    <Form.Item label='Output'>
                        <Radio.Group
                            aria-label='Output'
                            value={output}
                            disabled={busy || adding}
                            onChange={(event) => {
                                setOutput(event.target.value);
                                setMatches(null);
                                setError('');
                            }}
                        >
                            <Radio value='mask'>Mask</Radio>
                            <Radio value='polygon'>Polygon</Radio>
                        </Radio.Group>
                    </Form.Item>
                    <Form.Item label='CVAT label' htmlFor='sam-text-label'>
                        <Select
                            id='sam-text-label'
                            placeholder='Choose a label'
                            options={compatibleLabels.map((label) => ({ value: label.id, label: label.name }))}
                            value={labelId}
                            disabled={adding || !compatibleLabels.length}
                            onChange={setSelectedLabel}
                        />
                    </Form.Item>
                    {!compatibleLabels.length && (
                        <Alert type='info' message={`Add a ${output === 'polygon' ? 'Polygon' : 'Mask'} or Any label to this job.`} />
                    )}
                    {matches && (
                        <p role='status'>
                            {shapeCount ? `Found ${shapeCount} ${shapeName}.` : `No ${output}s to add.`}
                        </p>
                    )}
                </Form>
            )}
        </Modal>
    );
}
